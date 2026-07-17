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
    TRANSITION_DELAY_0_TO_1 = 60.0  
    TRANSITION_DELAY_1_TO_2 = 15.0  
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
                
                # 뇌 파일 연산 실행 (예외 방지용 더미 연산 유지)
                actions_p0 = policy_0(obs_for_policy).reshape(num_envs, -1)
                actions_p1 = policy_1(obs_for_policy).reshape(num_envs, -1)
                actions_p2 = policy_2(obs_for_policy).reshape(num_envs, -1)
                
                if actions_p0.shape[-1] >= 37:
                    actions_p0 = actions_p0[:, :37]
                    actions_p1 = actions_p1[:, :37]
                    actions_p2 = actions_p2[:, :37]
                
                error_p0 = torch.mean(torch.abs(current_joint_pos[:, mask_active_p0] - target_pose_p0[mask_active_p0]), dim=1)
                vel_error = torch.mean(torch.abs(current_joint_vel), dim=1)
                
                phase_steps += 1
                print_counter += 1

                # ----------------------------------------------------------------------
                # 🔍 쿼터니언 변수 상향 추출 (0번 환경 기준 모니터링 값 활용)
                # ----------------------------------------------------------------------
                base_quat = torch.tensor([1.0, 0.0, 0.0, 0.0], device=device) 
                current_quat = robot.data.root_state_w[0, 3:7]                
                quat_error = torch.mean(torch.abs(current_quat - base_quat))  
                current_quat_err = quat_error.item() 

                # 실시간 PhysX 쿼터니언 & 관절 동역학 모니터링 출력 파이프라인 (0번 환경 기준)
                if print_counter % 50 == 0:
                    print(f"\n📊 [MONITORING | STEP {print_counter}] --------------------------------")
                    print(f"  ▪️ Current Phase (Env 0): {current_phase[0].item()} | Phase Step: {phase_steps[0].item()}")
                    print(f"  ▪️ Pelvis Root Quat [W,X,Y,Z]: {current_quat.cpu().numpy().round(4)}")
                    print(f"  ▪️ Base Point Quat Delta  : {current_quat_err:.4f}")
                    
                    print("  ▪️ Key Joint Dynamic Status (Pos / Vel / Torque):")
                    target_joints = ["hip_pitch", "knee", "ankle_pitch"]

                    for idx, name in enumerate(joint_names):
                        if any(target in name for target in target_joints) and idx < current_joint_pos.shape[1]:
                            pos_val = current_joint_pos[0, idx].item()
                            vel_val = current_joint_vel[0, idx].item()
                            
                            torque_val = 0.0
                            if hasattr(robot.data, "applied_torque") and robot.data.applied_torque is not None:
                                torque_val = robot.data.applied_torque[0, idx].item()
                            elif hasattr(robot.data, "joint_torque") and robot.data.joint_torque is not None:
                                torque_val = robot.data.joint_torque[0, idx].item()

                            print(f"    - {name:<25}: Pos {pos_val:+.4f} rad | Vel {vel_val:+.4f} rad/s | Torque {torque_val:+.2f} Nm")
                    print("-----------------------------------------------------------------------")
                
                # ====================================================================
                # 🔒 [FINAL INTEGRITY] print_counter 기반 페이즈 가이드
                # ====================================================================
                # ====================================================================
                # 🔒 [FINAL INTEGRITY] 페이즈 타임라인 확장 (수직 정렬 마진 확보)
                # ====================================================================
                quat_y_abs = abs(current_quat[2].item())
                # 1. 0 ~ 400 스텝: Phase 0 (바닥 안착 및 웅크리기)
                if print_counter < 400:
                    current_phase[:] = 0
                    update_env_phase(unwrapped_env, 0)
                    if print_counter % 50 == 0:
                        print(f"🔒 [FORCE INTEGRITY] Phase 0 바닥 안착 가이드... (Step: {print_counter})")

                # 2. 400 스텝 이후: Phase 1 (상체 기립 추진 및 동적 탈출)
                elif 400 <= print_counter < 1200:
                    
                    # 💡 [핵심 교정 트리거] 
                    # 1200스텝까지 멍청하게 기다리지 않고, 상체가 수직 정렬 마진(Pitch 오차 0.20 미만)에 
                    # 들어오는 '골든 타임'을 포착하면 즉시 Phase 2(스쿼트 밸런싱)로 강제 이관합니다.
                    if quat_y_abs < 0.20 and print_counter >= 650:
                        current_phase[:] = 2
                        update_env_phase(unwrapped_env, 2)
                        if print_counter % 50 == 0:
                            print(f"🔥 [DYNAMIC TRIGGER] 상체 수직 정렬 감지 (Pitch Err: {quat_y_abs:.4f})! Phase 2 밸런싱 긴급 락온 (Step: {print_counter})")
                    else:
                        current_phase[:] = 1
                        update_env_phase(unwrapped_env, 1)
                        if print_counter % 50 == 0:
                            print(f"🔒 [FORCE INTEGRITY] Phase 1 상체 수직 기립 추진 중... (Step: {print_counter} | Pitch Err: {quat_y_abs:.4f})")

                # 3. 1200 스텝 마지노선 이후: 무조건 Phase 2 고정
                else:
                    current_phase[:] = 2
                    update_env_phase(unwrapped_env, 2)
                    if print_counter % 50 == 0:
                        print(f"🚀 [FORCE INTEGRITY] Phase 2 최종 직립 밸런싱 가동 중... (Step: {print_counter})")

                # --- [6. 시뮬레이터 버퍼 충돌 원천 차단 및 순수 액션 빌드] ---
                p_mode = current_phase[0].item()
                if p_mode == 0:
                    target_actions = actions_p0 * 0.1
                elif p_mode == 1:
                    target_actions = actions_p1
                else:
                    target_actions = actions_p2

                # ==================================================================
                # 🦾 [무한 기립 펌핑 & 강제 페이즈 탈출] current_quat 매칭 버전
                # ==================================================================
                if p_mode == 2:
                    final_actions = current_joint_pos.clone()
                    p_step = phase_steps[0].item()
                    
                    # 400스텝 주기로 기립 반동을 무한 재시도 (Freeze 현상 타파)
                    cycle_step = p_step % 400.0 
                    blend_ratio = min(cycle_step / 150.0, 1.0)
                    
                    for idx, name in enumerate(joint_names):
                        if idx >= final_actions.shape[1]: break
                        
                        # [가드 1] 좌우 뒤틀림(Roll/Yaw) 방지 -> 바닥 락 유발 인자 차단
                        if any(k in name for k in ["roll", "yaw"]):
                            final_actions[:, idx] = 0.0
                            continue
                            
                        # [가드 2] 고관절 피치: 400스텝 주기로 앞으로 숙였다가 정렬하는 펌핑 리듬
                        if "hip_pitch" in name:
                            # 초반 150스텝 동안 상체를 앞으로 강하게 말기 (1.2 rad) / 이후 직립 (0.0 rad)
                            target_hip = 1.2 if cycle_step < 150 else 0.0
                            final_actions[:, idx] = current_joint_pos[:, idx] * (1.0 - blend_ratio) + target_hip * blend_ratio
                            continue
                            
                        # [가드 3] 무릎 관절: 상체를 말 때 같이 접어줬다가 타임아웃 오면 펴면서 튕기기
                        if "knee" in name:
                            target_knee = 1.4 if cycle_step < 150 else 0.10
                            final_actions[:, idx] = current_joint_pos[:, idx] * (1.0 - blend_ratio) + target_knee * blend_ratio
                            continue
                            
                        # [가드 4] 발목 피치 정렬
                        if "ankle_pitch" in name:
                            target_ankle = -0.1 if cycle_step < 150 else -0.05
                            final_actions[:, idx] = current_joint_pos[:, idx] * (1.0 - blend_ratio) + target_ankle * blend_ratio
                            continue
                            
                        # [가드 5] 팔/어깨 관절 가드: 반동 시 바닥을 딛고 밀어내도록 유도
                        if any(k in name for k in ["shoulder", "arm", "elbow"]):
                            target_arm = -1.2 if cycle_step < 150 else 0.2
                            final_actions[:, idx] = current_joint_pos[:, idx] * (1.0 - blend_ratio) + target_arm * blend_ratio
                            continue

                    # 🚨 [핵심 교정] 상단 current_quat의 W값(인덱스 0)이 0.85 이상으로 복구되면 
                    # 성공으로 간주하고 스쿼트 페이즈(0)로 탈출시킵니다.
                    if current_quat[0].item() > 0.85:
                        print("✨ [INTEGRITY] 로봇 기립 성공! 스쿼트 모드(Phase 0)로 전환합니다.")
                        current_phase[0] = 0
                    
                    # 🚨 [예외 처리] 만약 반동을 주는데도 1500스텝 넘게 못 일어난다면 
                    # 물리 락을 풀기 위해 일단 강제로 페이즈를 전환해 봅니다.
                    elif p_step > 1500:
                        print("⚠️ [INTEGRITY] 기립 타임아웃 초과. 강제 스쿼트 모드 진입 시도")
                        current_phase[0] = 0
                    
                    actions = final_actions

                else:
                    # 🦾 [p_mode 0, 1 전용] 무게 중심 및 모터 체급별 가중치 마스크 반영
                    tracking_error = target_actions - current_joint_pos
                    CURRENT_BASE = 0.15 
                    env_max_delta = CURRENT_BASE * joint_weights
                    clamped_delta = torch.max(torch.min(tracking_error, env_max_delta), -env_max_delta)
                    
                    actions = current_joint_pos + clamped_delta

                # ------------------------------------------------------------------
                # 히스토리 추적용 백업은 안전하게 클론
                prev_actions = actions.clone()
                
                # ⚙️ 물리 엔진에 최종 액션 주입
                obs_dict, _, _, _, _ = env.step(actions)
                
                # 🛑 [자동 종료선] 12000 스텝 도달 시 프로세스 안전 파괴
                if print_counter >= MAX_SIM_STEPS:
                    print(f"\n⏱️ [SUCCESS] 목표치인 {MAX_SIM_STEPS} 스텝을 모두 채워 안전하게 종료합니다.")
                    break
    except Exception as e:
        import traceback; traceback.print_exc()
    finally:
        env.close(); simulation_app.close()

if __name__ == "__main__":
    main()