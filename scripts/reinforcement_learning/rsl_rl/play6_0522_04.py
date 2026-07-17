import argparse
import sys
import torch
import gymnasium as gym
import re
import numpy as np
from isaaclab.app import AppLauncher
import cli_args

# 1. 인자 처리 및 앱 실행
parser = argparse.ArgumentParser(description="G1 Phase Chaining: Pure Physics Deployment (37 DOF)")
parser.add_argument("--task", type=str, default="Jang_work", help="Name of the task.")
parser.add_argument("--num_envs", type=int, default=4, help="Number of environments.")
cli_args.add_rsl_rl_args(parser)
AppLauncher.add_app_launcher_args(parser)
args_cli, hydra_args = parser.parse_known_args()

sys.argv = [sys.argv[0]] + hydra_args
app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

from isaaclab_tasks.utils.hydra import hydra_task_config
import isaaclab_tasks

def update_env_phase(env, phase_val):
    if hasattr(env, "cfg"):
        env.cfg.phase = phase_val
    if hasattr(env, "phase"):
        env.phase = phase_val

@hydra_task_config(args_cli.task, "rsl_rl_cfg_entry_point")
def main(env_cfg, agent_cfg):
    env_cfg.scene.num_envs = args_cli.num_envs
    env_cfg.phase = 0  
    
    # jang5.py 환경 빌드
    env = gym.make(args_cli.task, cfg=env_cfg)
    unwrapped_env = env.unwrapped
    device = unwrapped_env.device
    num_envs = unwrapped_env.num_envs
    robot = unwrapped_env.scene["robot"]
    
    act_dim = unwrapped_env.action_manager.total_action_dim 
    num_dof = act_dim 

    # --- [1. Gain 설정 강제 동기화: Isaac Lab 우회 파이프라인 정교화] ---
    try:
        if hasattr(robot, "data") and hasattr(robot.data, "actuator_stiffness") and robot.data.actuator_stiffness is not None:
            robot.data.actuator_stiffness[:] = 150.0
            robot.data.actuator_damping[:] = 25.0
            print("✅ [PHYSICS] Actuator Data 뷰를 통해 37개 전 축 관절 게인 강제 동기화 완료!")
        elif hasattr(robot, "root_physx_view") and hasattr(robot.root_physx_view, "set_gains"):
            robot.root_physx_view.set_gains(
                stiffness=np.full(robot.num_joints, 150.0, dtype=np.float32),
                damping=np.full(robot.num_joints, 25.0, dtype=np.float32),
                joint_indices=np.arange(robot.num_joints, dtype=np.int32)
            )
            print(f"✅ [PHYSICS] PhysX View를 통해 {robot.num_joints}개 관절에 모터 파워 주입 성공!")
        else:
            for actuator in robot.cfg.actuators.values():
                actuator.stiffness = 150.0
                actuator.damping = 25.0
            print("✅ [PHYSICS] 로봇 에셋 설정 원천 소스(Cfg)에 게인 주입 완료!")
    except Exception as e:
        print(f"⚠️ 게인 하드코딩 우회로 작동 중 가벼운 예외 발생 (자동 방어선 유지): {e}")

    # --- [2. 학습된 정책(Policy) 로드] ---
    try:
        policy_0 = torch.jit.load("logs/rsl_rl/g1_flat/lie/exported/policy.pt").to(device)
        policy_1 = torch.jit.load("logs/rsl_rl/g1_flat/ready/exported/policy.pt").to(device)
        policy_2 = torch.jit.load("logs/rsl_rl/g1_flat/stand/exported/policy.pt").to(device)
        print("✅ [POLICY] Phase 0, 1, 2 모든 뇌(Policy) 파일 정상 로드 완료.")
    except Exception as e:
        print(f"❌ 정책 로드 실패: {e}"); return

    # --- [3. 37차원 타겟 및 Baseline 텐서 초기화] ---
    joint_names = robot.joint_names
    
    def create_target_tensors(target_dict):
        target_pose = torch.zeros(num_dof, device=device)
        mask_active = torch.zeros(num_dof, dtype=torch.bool, device=device)
        for i, name in enumerate(joint_names):
            if i >= num_dof: break
            for key, val in target_dict.items():
                if key in name or re.match(key, name):
                    target_pose[i] = val
                    mask_active[i] = True
        return target_pose, mask_active

    # 순정 오프셋 및 목표 각도 매핑
    target_dict_p0 = {"left_hip_pitch_joint": -1.6426, "right_hip_pitch_joint": -1.6426, "torso_joint": -0.0016} 
    baseline_dict_p1 = {"left_hip_pitch_joint": -1.6461, "right_hip_pitch_joint": -1.6426, "torso_joint": -0.0016}
    baseline_dict_p2 = {
        "left_hip_pitch_joint": -0.4, "right_hip_pitch_joint": -0.4, 
        "torso_joint": -0.05, "knee": 0.7, "ankle_pitch": -0.3
    }

    target_pose_p0, mask_active_p0 = create_target_tensors(target_dict_p0)
    baseline_p0 = target_pose_p0.clone()
    baseline_p1, _ = create_target_tensors(baseline_dict_p1)
    baseline_p2, _ = create_target_tensors(baseline_dict_p2)

    # --- [4. 제어 상태 변수 초기화] ---
    obs_dict, _ = env.reset()
    current_phase = torch.zeros(num_envs, dtype=torch.long, device=device) 
    phase_steps = torch.zeros(num_envs, dtype=torch.float, device=device)
    
    dynamic_baseline = baseline_p0.clone().repeat(num_envs, 1)
    source_baseline = baseline_p0.clone().repeat(num_envs, 1)
    target_baseline = baseline_p0.clone().repeat(num_envs, 1)
    
    frozen_action = torch.zeros((num_envs, act_dim), device=device)
    prev_actions = torch.zeros((num_envs, act_dim), device=device)

    is_waiting_0_to_1 = torch.zeros(num_envs, dtype=torch.bool, device=device)
    wait_steps_0_to_1 = torch.zeros(num_envs, dtype=torch.float, device=device)
    is_waiting_1_to_2 = torch.zeros(num_envs, dtype=torch.bool, device=device)
    wait_steps_1_to_2 = torch.zeros(num_envs, dtype=torch.float, device=device)
    
    # 타임스텝 및 보간 가속 세팅 (체감 물리 속도 상향 버전)
    TRANSITION_DELAY_0_TO_1 = 80.0  
    TRANSITION_DELAY_1_TO_2 = 30.0  
    BLEND_STEPS = 40.0 

    # 디버그용 출력 카운터
    print_counter = 0
    # ==========================================================================
    # 🦾 [추가] 37자유도 관절 가중치(joint_weights) 및 시뮬레이션 제어 변수 선언
    # ==========================================================================
    MAX_SIM_STEPS = 3000  # ⏱️ 목표치인 2000스텝 자동 종료 기준선 정의
    
    # 37개 관절에 대응하는 기본 가중치 1.0 텐서 생성
    joint_weights = torch.ones((num_envs, num_dof), device=device)

    # 로봇의 기립과 밸런싱을 좌우하는 핵심 하체 관절에 파워 가중치 매핑
    for idx, name in enumerate(joint_names):
        if idx >= num_dof: break
        
        # 1. 고관절(Hip) 및 무릎(Knee): 누운 상태에서 치고 올라오려면 가장 큰 모멘텀 필요
        if any(k in name for k in ["hip_pitch", "knee"]):
            joint_weights[:, idx] = 4.5  # 기본 마진의 4.5배 강력 추종
            
        # 2. 발목(Ankle): 지면을 디디고 중심을 잡아야 하므로 정밀하고 빠른 복원력 필요
        elif "ankle" in name:
            joint_weights[:, idx] = 3.0  # 기본 마진의 3.0배 추종
            
        # 3. 상체 코어(Torso / Waist): 몸통이 흔들리면 전체 밸런스가 무너지므로 가속 보정
        elif "torso" in name or "waist" in name:
            joint_weights[:, idx] = 2.5
            
        # 4. 팔 및 손가락(Arm / Shoulder / Elbow): 기립 시 큰 부하가 없으므로 과보상 방지를 위해 마진 축소
        elif any(k in name for k in ["shoulder", "elbow", "arm"]):
            joint_weights[:, idx] = 0.5  # 부드럽게 쫓아가도록 제어
            
    print("✅ [SYSTEM] 37자유도 부위별 동적 물리 가중치(joint_weights) 매핑 완료!")
    # ==========================================================================
    print(f"\n========== 🚀 Pure Physics Chaining System Online (37 DOF Mode) ==========")
    
    try:
        # 루프 진입 전, 상단 강제 타임라인에 의해 제어권이 꼬이는 것을 방지하는 플래그 변수 선언
        is_phase_overridden = False 

        while simulation_app.is_running():
            with torch.inference_mode():
                obs = obs_dict["policy"] 
                
                # 310차원 오버플로우 제로 패딩
                if obs.shape[-1] == 37:
                    padding_size = 310 - 37
                    padding = torch.zeros((obs.shape[0], padding_size), device=obs.device, dtype=obs.dtype)
                    obs_for_policy = torch.cat([obs, padding], dim=-1)
                else:
                    obs_for_policy = obs
                
                current_joint_pos = robot.data.joint_pos[:, :num_dof]
                current_joint_vel = robot.data.joint_vel[:, :num_dof]
                
                # 뇌 파일 연산 실행
                actions_p0 = policy_0(obs_for_policy).reshape(num_envs, -1)
                actions_p1 = policy_1(obs_for_policy).reshape(num_envs, -1)
                actions_p2 = policy_2(obs_for_policy).reshape(num_envs, -1)
                
                if actions_p0.shape[-1] >= 37:
                    actions_p0 = actions_p0[:, :37]
                    actions_p1 = actions_p1[:, :37]
                    actions_p2 = actions_p2[:, :37]
                    
                phase_steps += 1
                print_counter += 1

                # ----------------------------------------------------------------------
                # 🔍 쿼터니언 및 Base 기하학 변수 추출
                # ----------------------------------------------------------------------
                base_quat = torch.tensor([1.0, 0.0, 0.0, 0.0], device=device) 
                current_quat = robot.data.root_state_w[0, 3:7]  # [W, X, Y, Z]
                quat_error = torch.mean(torch.abs(current_quat - base_quat))  
                current_quat_err = quat_error.item() 
                
                # 골반(Pelvis)의 실제 지면 높이 추적 (누워서 오판하는 것 방지용)
                pelvis_z = robot.data.root_state_w[0, 2].item() 
                
                # 실시간 모니터링 출력 (50스텝 주기)
                if print_counter % 100 == 0:
                    print(f"\n📊 [MONITORING | STEP {print_counter}] --------------------------------")
                    print(f"  ▪️ Current Phase (Env 0): {current_phase[0].item()} | Phase Step: {phase_steps[0].item()}")
                    print(f"  ▪️ Pelvis Root Z-Height      : {pelvis_z:.4f} m")
                    print(f"  ▪️ Pelvis Root Quat [W,X,Y,Z]: {current_quat.cpu().numpy().round(4)}")
                    print("  ▪️ Key Joint Dynamic Status (Pos / Vel):")
                    target_joints = ["hip_pitch", "knee", "shoulder_pitch"]

                    for idx, name in enumerate(joint_names):
                        if any(target in name for target in target_joints) and idx < current_joint_pos.shape[1]:
                            pos_val = current_joint_pos[0, idx].item()
                            vel_val = current_joint_vel[0, idx].item()
                            print(f"    - {name:<25}: Pos {pos_val:+.4f} rad | Vel {vel_val:+.4f} rad/s")
                    print("-----------------------------------------------------------------------")
                
                # ====================================================================
                # 🔒 [FINAL INTEGRITY] 타임라인 시퀀스 가이드 (플래그 락 적용)
                # ====================================================================
                quat_y_abs = abs(current_quat[2].item())
                quat_x_abs = abs(current_quat[1].item())
                
                # 하단 가드 블록이 Phase 0으로 락을 걸지 않은 경우에만 타임라인 강제 스케줄링 작동
                if not is_phase_overridden:
                    if print_counter < 400:
                        current_phase[:] = 0
                        update_env_phase(unwrapped_env, 0)
                    elif 400 <= print_counter < 1200:
                        # 상체 수직 정렬 마진 포착 시 Phase 2 스쿼트 밸런싱으로 고속 패스
                        if quat_y_abs < 0.15 and quat_x_abs < 0.15 and print_counter >= 650:
                            current_phase[:] = 2
                            update_env_phase(unwrapped_env, 2)
                            print(f"🔥 [DYNAMIC TRIGGER] 상체 정렬 포착! Phase 2 밸런싱 가동 (Step: {print_counter})")
                        else:
                            current_phase[:] = 1
                            update_env_phase(unwrapped_env, 1)
                    else:
                        current_phase[:] = 2
                        update_env_phase(unwrapped_env, 2)

                # ====================================================================
                # ⚙️ [액션 라우팅 & 가드 통합 부모 엔진]
                # ====================================================================
                p_mode = current_phase[0].item()
                
                if p_mode == 0:
                    # 스쿼트 모드 진입 시 과도한 급발진 방지를 위해 서서히 게인 복구 (0.5 배율로 안정화)
                    actions = actions_p0 * 0.5 
                elif p_mode == 1:
                    actions = actions_p1
                else:
                    actions = actions_p2

                # 🔥 기립 및 짚기 모드 (Phase 1, 2) 보정 가드 블록
                if p_mode in [1, 2]:
                    final_actions = actions.clone()  
                    p_step = phase_steps[0].item()
                    
                    # [주기 튜닝] 300스텝 주기: 150스텝 압축(웅크리기) -> 150스텝 폭발적 업리프팅
                    cycle_step = p_step % 300.0 
                    
                    # 추진 페이즈(150스텝 이후)에서 시간이 지날수록 더 강하게 밀어붙이도록 스케일링 가중치 계산
                    if cycle_step < 150:
                        blend_ratio = min(cycle_step / 150.0, 1.0)
                        is_push_phase = False
                    else:
                        blend_ratio = min((cycle_step - 150.0) / 150.0, 1.0)
                        is_push_phase = True
                    
                    for idx, name in enumerate(joint_names):
                        if idx >= final_actions.shape[1]: break
                        
                        # [치트키 1] 다리 찢어짐 및 롤링 축 원천 잠금 (에너지 손실 차단)
                        if "hip_roll" in name or "roll" in name or "yaw" in name:
                            final_actions[:, idx] = 0.0
                            continue
                            
                        # 🦾 [상체 가이드] 팔짚기 반동 가속
                        if any(k in name for k in ["shoulder_pitch", "arm_pitch"]):
                            # 웅크릴 때 팔을 살짝 들었다가(-0.1), 푸쉬할 때 지면을 최대 토크 축(-2.1 rad)으로 강타
                            target_shoulder = -0.1 if not is_push_phase else -2.1
                            # final_actions[:, idx] = final_actions[:, idx] * (1.0 - blend_ratio) + target_shoulder * blend_ratio
                            final_actions[:, idx] = final_actions[:, idx] * 0.7 + target_hip * 0.3
                            continue
                        if "elbow" in name:
                            # 웅크릴 때 팔꿈치를 직각(1.2)으로 접어 에너지를 모으고, 푸쉬할 때 완전 전개(0.0)
                            target_elbow = 1.2 if not is_push_phase else -0.1
                            # final_actions[:, idx] = final_actions[:, idx] * (1.0 - blend_ratio) + target_elbow * blend_ratio
                            final_actions[:, idx] = final_actions[:, idx] * 0.7 + target_hip * 0.3
                            continue
                            
                        # 🦵 [하체 핵심 교정] 쳐진 Pelvis를 구출하기 위한 폭발적 Over-Extension 궤적
                        # 블록 내 코드 변경
                        if "hip_pitch" in name:
                            if pelvis_z > 0.21:
                                # 기립 성공 시, 강제 보정을 끄고 정책(actions)에게 완전히 맡깁니다.
                                continue 
                            else:
                                # 기립 전에는 기존 보정 유지
                                target_hip = 1.4 if not is_push_phase else -0.6
                                final_actions[:, idx] = final_actions[:, idx] * 0.7 + target_hip * 0.3
                            continue
                            
                        if "knee" in name:
                            # 웅크릴 때 깊게 스쿼트(1.6), 
                            # 푸쉬할 때는 무릎이 도중에 풀리지 않고 수직 항력을 끝까지 밀어내도록 강한 마이너스 영역(-0.1)까지 락아웃 유도
                            target_knee = 1.6 if not is_push_phase else -0.1
                            # final_actions[:, idx] = final_actions[:, idx] * (1.0 - blend_ratio) + target_knee * blend_ratio
                            final_actions[:, idx] = final_actions[:, idx] * 0.7 + target_hip * 0.3
                            continue
                            
                        if "ankle_pitch" in name:
                            # 발목을 지면에 단단히 고정하여 CoM이 발바닥 중심축으로 밀려 들어오도록 피칭 제어
                            target_ankle = -0.5 if not is_push_phase else -0.3
                            # final_actions[:, idx] = final_actions[:, idx] * (1.0 - blend_ratio) + target_ankle * blend_ratio
                            final_actions[:, idx] = final_actions[:, idx] * 0.7 + target_hip * 0.3
                            continue

                    # ------------------------------------------------------------------
                    # 🚨 [수정 완료] 판정 가드 및 페이즈 탈출/리셋 조건문 (Time-out 추가)
                    # ------------------------------------------------------------------
                    actions = final_actions

                    # [Time-out Switch] 0번 페이즈에서 너무 오래 머물면 강제로 1번으로 밀어넣기
                    if current_phase[0].item() == 0 and print_counter > 500:
                        print(f"⚠️ [TIMEOUT] Phase 0 대기 시간 초과! 1번 페이즈(기립)로 강제 전환합니다.")
                        current_phase[:] = 1
                        update_env_phase(unwrapped_env, 1)

                    # [기립 탈출 조건] 
                    if pelvis_z > 0.21:
                        # 밸런싱(2)으로 넘어가고, 더 이상 0번으로 돌아가지 않도록 플래그 설정
                        current_phase[:] = 2
                        update_env_phase(unwrapped_env, 2)
                        is_phase_overridden = True 
                        print(f"✨ [STABLE] 기립 성공! Phase 2 밸런싱 모드 고정 (Height: {pelvis_z:.3f}m)")
                        
                        # 락업 방지를 위한 가감속 (Phase 2 전환 직후에만 실행)
                        for idx, name in enumerate(joint_names):
                            if "pitch" in name or "knee" in name:
                                actions[:, idx] = actions[:, idx] * 0.2 

                    # [기존 리셋 조건]
                    elif cycle_step == 0 and pelvis_z < 0.14:
                        # is_phase_overridden이 False일 때만 리셋 허용
                        if not is_phase_overridden:
                            print("⚠️ [LOGIC RESET] 기립 실패 및 완전 추락 감지 -> 반동 시퀀스 재충전")
                            phase_steps[:] = 0

                # ------------------------------------------------------------------
                # 히스토리 추적용 백업 및 안전한 엔진 전송
                # ------------------------------------------------------------------
                prev_actions = actions.clone()
                
                # 물리 엔진에 최종 액션 주입
                obs_dict, _, _, _, _ = env.step(actions)
                
                # 자동 종료선
                if print_counter >= MAX_SIM_STEPS:
                    print(f"\n⏱️ [SUCCESS] 목표치인 {MAX_SIM_STEPS} 스텝을 모두 채워 안전하게 종료합니다.")
                    break
    except Exception as e:
        import traceback; traceback.print_exc()
    finally:
        env.close(); simulation_app.close()

if __name__ == "__main__":
    main()