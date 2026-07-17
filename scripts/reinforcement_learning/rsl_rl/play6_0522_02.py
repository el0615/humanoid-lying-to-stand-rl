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
    
    # 환경 빌드
    env = gym.make(args_cli.task, cfg=env_cfg)
    unwrapped_env = env.unwrapped
    device = unwrapped_env.device
    num_envs = unwrapped_env.num_envs
    robot = unwrapped_env.scene["robot"]
    
    act_dim = unwrapped_env.action_manager.total_action_dim 
    num_dof = act_dim 

    # --- [1. Gain 설정 강제 동기화] ---
    try:
        if hasattr(robot, "data") and hasattr(robot.data, "actuator_stiffness") and robot.data.actuator_stiffness is not None:
            robot.data.actuator_stiffness[:] = 150.0
            robot.data.actuator_damping[:] = 25.0
            print("✅ [PHYSICS] Actuator Data 뷰를 통해 게인 강제 동기화 완료!")
        elif hasattr(robot, "root_physx_view") and hasattr(robot.root_physx_view, "set_gains"):
            robot.root_physx_view.set_gains(
                stiffness=np.full(robot.num_joints, 150.0, dtype=np.float32),
                damping=np.full(robot.num_joints, 25.0, dtype=np.float32),
                joint_indices=np.arange(robot.num_joints, dtype=np.int32)
            )
            print(f"✅ [PHYSICS] PhysX View를 통해 모터 파워 주입 성공!")
        else:
            for actuator in robot.cfg.actuators.values():
                actuator.stiffness = 150.0
                actuator.damping = 25.0
            print("✅ [PHYSICS] 로봇 에셋 설정 원천 소스(Cfg)에 게인 주입 완료!")
    except Exception as e:
        print(f"⚠️ 게인 하드코딩 우회로 중 예외 발생: {e}")

    # --- [2. 학습된 정책(Policy) 로드] ---
    try:
        policy_0 = torch.jit.load("logs/rsl_rl/g1_flat/lie/exported/policy.pt").to(device)
        policy_1 = torch.jit.load("logs/rsl_rl/g1_flat/ready/exported/policy.pt").to(device)
        policy_2 = torch.jit.load("logs/rsl_rl/g1_flat/stand/exported/policy.pt").to(device)
        print("✅ [POLICY] Phase 0, 1, 2 모든 정책 파일 정상 로드 완료.")
    except Exception as e:
        print(f"❌ 정책 로드 실패: {e}"); return

    # --- [3. 관절 및 텐서 초기화] ---
    joint_names = robot.joint_names

    # --- [4. 제어 상태 및 질문하신 대기/보간 변수 부활] ---
    obs_dict, _ = env.reset()
    current_phase = torch.zeros(num_envs, dtype=torch.long, device=device) 
    phase_steps = torch.zeros(num_envs, dtype=torch.float, device=device)
    
    prev_actions = torch.zeros((num_envs, act_dim), device=device)
    print_counter = 0
    MAX_SIM_STEPS = 3000  

    # 💡 [질문하신 파트 부활 및 확장] 페이즈 전이 완충 변수 시스템
    is_waiting_0_to_1 = torch.zeros(num_envs, dtype=torch.bool, device=device)
    wait_steps_0_to_1 = torch.zeros(num_envs, dtype=torch.float, device=device)
    is_waiting_1_to_2 = torch.zeros(num_envs, dtype=torch.bool, device=device)
    wait_steps_1_to_2 = torch.zeros(num_envs, dtype=torch.float, device=device)
    
    # Phase 2/1에서 완전히 0(스쿼트 정착)으로 넘어갈 때의 완충 타이머 추가
    is_waiting_to_p0 = torch.zeros(num_envs, dtype=torch.bool, device=device)
    wait_steps_to_p0 = torch.zeros(num_envs, dtype=torch.float, device=device)

    TRANSITION_DELAY_0_TO_1 = 60.0  
    TRANSITION_DELAY_1_TO_2 = 15.0  
    TRANSITION_DELAY_TO_P0  = 20.0  # 정점 포착 후 안정화 대기 시간
    BLEND_STEPS = 40.0 
    
    # 37개 관절 대응 동적 물리 가중치
    joint_weights = torch.ones((num_envs, num_dof), device=device)
    for idx, name in enumerate(joint_names):
        if idx >= num_dof: break
        if any(k in name for k in ["hip_pitch", "knee"]):
            joint_weights[:, idx] = 4.5  
        elif "ankle" in name:
            joint_weights[:, idx] = 3.0  
        elif "torso" in name or "waist" in name:
            joint_weights[:, idx] = 2.5
        elif any(k in name for k in ["shoulder", "elbow", "arm"]):
            joint_weights[:, idx] = 0.5  
            
    print("✅ [SYSTEM] 부위별 동적 가중치 및 완충 대기 시스템 매핑 완료!")
    print(f"\n========== 🚀 Pure Physics Chaining System Online (37 DOF Mode) ==========")
    
    try:
        is_phase_overridden = False 

        while simulation_app.is_running():
            with torch.inference_mode():
                obs = obs_dict["policy"] 
                
                if obs.shape[-1] == 37:
                    padding_size = 310 - 37
                    padding = torch.zeros((obs.shape[0], padding_size), device=obs.device, dtype=obs.dtype)
                    obs_for_policy = torch.cat([obs, padding], dim=-1)
                else:
                    obs_for_policy = obs
                
                current_joint_pos = robot.data.joint_pos[:, :num_dof]
                current_joint_vel = robot.data.joint_vel[:, :num_dof]
                
                # 모든 뇌 추론 실행
                actions_p0 = policy_0(obs_for_policy).reshape(num_envs, -1)
                actions_p1 = policy_1(obs_for_policy).reshape(num_envs, -1)
                actions_p2 = policy_2(obs_for_policy).reshape(num_envs, -1)
                
                if actions_p0.shape[-1] >= 37:
                    actions_p0 = actions_p0[:, :37]
                    actions_p1 = actions_p1[:, :37]
                    actions_p2 = actions_p2[:, :37]
                    
                phase_steps += 1
                print_counter += 1

                # 기하학 상태 파악
                current_quat = robot.data.root_state_w[0, 3:7]  # [W, X, Y, Z]
                pelvis_z = robot.data.root_state_w[0, 2].item() 

                if print_counter % 50 == 0:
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
                # 🔒 [FINAL INTEGRITY] 타임라인 시퀀스 가이드 및 상호 간섭 차단
                # ====================================================================
                quat_y_abs = abs(current_quat[2].item())
                quat_x_abs = abs(current_quat[1].item())
                
                if not is_phase_overridden:
                    if print_counter < 400:
                        current_phase[:] = 0
                        update_env_phase(unwrapped_env, 0)
                    elif 400 <= print_counter < 1200:
                        if quat_y_abs < 0.15 and quat_x_abs < 0.15 and print_counter >= 650:
                            current_phase[:] = 2
                            update_env_phase(unwrapped_env, 2)
                        else:
                            current_phase[:] = 1
                            update_env_phase(unwrapped_env, 1)
                    else:
                        # 💡 1200스텝 이후 기립이 덜 되었으면(Z < 0.22) 강제로 Phase 2로 밀어붙이지 않고 추진력(Phase 1) 유지
                        if pelvis_z < 0.22:
                            current_phase[:] = 1
                            update_env_phase(unwrapped_env, 1)
                        else:
                            current_phase[:] = 2
                            update_env_phase(unwrapped_env, 2)

                # ====================================================================
                # ⚙️ [액션 라우팅 & 보정 가드 통합 부모 엔진 - 물리 안정화 버전]
                # ====================================================================
                p_mode = current_phase[0].item()

                if p_mode == 0:
                    actions = actions_p0 * 0.4  # 출력 세기 약간 다운 (안정성 확보)
                elif p_mode == 1:
                    actions = actions_p1
                else:
                    actions = actions_p2

                # 기립 및 짚기 보정 가드 연산
                if p_mode in [1, 2] and not is_phase_overridden:
                    final_actions = actions.clone()  
                    p_step = phase_steps[0].item()
                    cycle_step = p_step % 300.0 
                    
                    if cycle_step < 150:
                        blend_ratio = min(cycle_step / 150.0, 1.0)
                        is_push_phase = False
                    else:
                        blend_ratio = min((cycle_step - 150.0) / 150.0, 1.0)
                        is_push_phase = True
                    
                    for idx, name in enumerate(joint_names):
                        if idx >= final_actions.shape[1]: break
                        if "hip_roll" in name or "roll" in name or "yaw" in name:
                            final_actions[:, idx] = 0.0
                            continue
                        if any(k in name for k in ["shoulder_pitch", "arm_pitch"]):
                            target_shoulder = -0.3 if not is_push_phase else -1.8 # 각도 완화
                            final_actions[:, idx] = final_actions[:, idx] * (1.0 - blend_ratio) + target_shoulder * blend_ratio
                            continue
                        if "elbow" in name:
                            target_elbow = 0.8 if not is_push_phase else 0.1
                            final_actions[:, idx] = final_actions[:, idx] * (1.0 - blend_ratio) + target_elbow * blend_ratio
                            continue
                        if "hip_pitch" in name:
                            target_hip = 1.0 if not is_push_phase else -0.4 # 과도한 굴곡 제한
                            final_actions[:, idx] = final_actions[:, idx] * (1.0 - blend_ratio) + target_hip * blend_ratio
                            continue
                        if "knee" in name:
                            # 💡 범인이었던 무릎 각도의 급격한 변화율을 제어 (최대 굴곡을 1.2로 하향 조정)
                            target_knee = 1.2 if not is_push_phase else 0.1 
                            final_actions[:, idx] = final_actions[:, idx] * (1.0 - blend_ratio) + target_knee * blend_ratio
                            continue
                        if "ankle_pitch" in name:
                            target_ankle = -0.3 if not is_push_phase else -0.2
                            final_actions[:, idx] = final_actions[:, idx] * (1.0 - blend_ratio) + target_ankle * blend_ratio
                            continue

                    actions = final_actions

                    # ------------------------------------------------------------------
                    # 🚨 [부활 및 개선] 대기 타이머(Delay)와 블렌딩 기반의 완벽한 0단계 탈출문
                    # ------------------------------------------------------------------
                    if current_quat[0].item() > 0.55 and pelvis_z > 0.22:
                        if not is_waiting_to_p0[0]:
                            is_waiting_to_p0[:] = True
                            wait_steps_to_p0[:] = 0
                            print(f"🎯 [TRIGGER] 목표 고도 확보 ({pelvis_z:.3f}m). 안전 딜레이 버퍼 가동 시작.")
                        
                        wait_steps_to_p0 += 1
                        
                        # 💡 BLEND_STEPS를 이용하여 푸쉬 강제 보정력을 서서히 흐려지게 만듦 (Soft Hand-off)
                        if wait_steps_to_p0[0].item() <= BLEND_STEPS:
                            fade_ratio = wait_steps_to_p0[0].item() / BLEND_STEPS
                            # 보정 액션을 서서히 소거하여 충격 없는 자연스러운 페이즈 교체 유도
                            actions = actions * (1.0 - fade_ratio)
                        
                        # 지정된 딜레이(TRANSITION_DELAY_TO_P0)를 채우면 안전하게 완전 이양
                        if wait_steps_to_p0[0].item() >= TRANSITION_DELAY_TO_P0:
                            print(f"✨ [DOCKING SUCCESS] 완충 전이 완료. Phase 0 스쿼트 정책에 주도권을 100% 위임합니다.")
                            current_phase[:] = 0
                            update_env_phase(unwrapped_env, 0)
                            actions = actions_p0 * 0.5  # 순수 policy_0의 완화 출력 적용
                            phase_steps[:] = 0  
                            is_phase_overridden = True
                    else:
                        # 조건을 상실하면 타이머 리셋
                        if is_waiting_to_p0[0]:
                            print("⚠️ [DOCKING CANCEL] 전이 도중 모멘텀 상실 - 타이머 리셋 및 복구 모드 복귀")
                            is_waiting_to_p0[:] = False
                            wait_steps_to_p0[:] = 0

                    if cycle_step == 0 and pelvis_z < 0.14:
                        print("⚠️ [LOGIC RESET] 기립 실패 및 완전 추락 감지 -> 반동 시퀀스 재충전")
                        phase_steps[:] = 0
                        is_waiting_to_p0[:] = False
                        wait_steps_to_p0[:] = 0

                # ------------------------------------------------------------------
                # 최종 전송 파이프라인
                # ------------------------------------------------------------------
                # ------------------------------------------------------------------
                # 🚨 [신규 추가] 급격한 액션 변화율 제한 (Rate Limiter) 및 클리핑
                # ------------------------------------------------------------------
                # 이전 액션과의 차이가 너무 크면 물리 엔진이 터지므로, 프레임당 최대 변화량을 0.15 rad로 가드
                if print_counter > 1:
                    action_delta = actions - prev_actions
                    action_delta = torch.clamp(action_delta, -0.15, 0.15)
                    actions = prev_actions + action_delta

                # 혹시 모를 비정상 대형 출력 방어 (최종 클리핑)
                actions = torch.clamp(actions, -3.14, 3.14)

                # 최종 전송 파이프라인
                actions = actions * joint_weights
                prev_actions = actions.clone()
                            
                obs_dict, _, _, _, _ = env.step(actions)
                
                if print_counter >= MAX_SIM_STEPS:
                    print(f"\n⏱️ [SUCCESS] 목표치인 {MAX_SIM_STEPS} 스텝을 모두 채워 안전하게 종료합니다.")
                    break
    except Exception as e:
        import traceback; traceback.print_exc()
    finally:
        env.close(); simulation_app.close()

if __name__ == "__main__":
    main()