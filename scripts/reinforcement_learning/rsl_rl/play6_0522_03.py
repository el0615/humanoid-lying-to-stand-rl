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
            print("✅ [PHYSICS] 게인 강제 동기화 완료!")
        elif hasattr(robot, "root_physx_view") and hasattr(robot.root_physx_view, "set_gains"):
            robot.root_physx_view.set_gains(
                stiffness=np.full(robot.num_joints, 150.0, dtype=np.float32),
                damping=np.full(robot.num_joints, 25.0, dtype=np.float32),
                joint_indices=np.arange(robot.num_joints, dtype=np.int32)
            )
        else:
            for actuator in robot.cfg.actuators.values():
                actuator.stiffness = 150.0
                actuator.damping = 25.0
    except Exception as e:
        print(f"⚠️ 게인 설정 예외 방어: {e}")

    # --- [2. 학습된 정책 로드] ---
    try:
        policy_0 = torch.jit.load("logs/rsl_rl/g1_flat/lie/exported/policy.pt").to(device)
        policy_1 = torch.jit.load("logs/rsl_rl/g1_flat/ready/exported/policy.pt").to(device)
        policy_2 = torch.jit.load("logs/rsl_rl/g1_flat/stand/exported/policy.pt").to(device)
        print("✅ [POLICY] 모든 뇌 파일 정상 로드 완료.")
    except Exception as e:
        print(f"❌ 정책 로드 실패: {e}"); return

    joint_names = robot.joint_names

    # --- [3. 제어 상태 변수 및 변동 가중치 최적화] ---
    obs_dict, _ = env.reset()
    current_phase = torch.zeros(num_envs, dtype=torch.long, device=device) 
    phase_steps = torch.zeros(num_envs, dtype=torch.float, device=device)
    
    prev_actions = torch.zeros((num_envs, act_dim), device=device)
    print_counter = 0
    MAX_SIM_STEPS = 3000  

    # 🚨 [수정] 튕김 방지를 위해 무리한 고배율(4.5배)을 안전 보정 배율로 하향 조정
    joint_weights = torch.ones((num_envs, num_dof), device=device)
    for idx, name in enumerate(joint_names):
        if idx >= num_dof: break
        if any(k in name for k in ["hip_pitch", "knee"]):
            joint_weights[:, idx] = 1.8  # 4.5 -> 1.8로 하향 (급발진 충격 흡수)
        elif "ankle" in name:
            joint_weights[:, idx] = 1.5  # 3.0 -> 1.5로 하향
        elif "torso" in name or "waist" in name:
            joint_weights[:, idx] = 1.3
        elif any(k in name for k in ["shoulder", "elbow", "arm"]):
            joint_weights[:, idx] = 0.5

    print("✅ [SYSTEM] 안전 필터가 적용된 관절 가중치 매핑 완료.")
    print(f"\n========== 🚀 Anti-Explosion Chaining Loop Start ==========")
    
    try:
        is_phase_overridden = False 

        while simulation_app.is_running():
            with torch.inference_mode():
                obs = obs_dict["policy"] 
                
                # 310차원 패딩
                if obs.shape[-1] == 37:
                    padding_size = 310 - 37
                    padding = torch.zeros((obs.shape[0], padding_size), device=obs.device, dtype=obs.dtype)
                    obs_for_policy = torch.cat([obs, padding], dim=-1)
                else:
                    obs_for_policy = obs
                
                current_joint_pos = robot.data.joint_pos[:, :num_dof]
                current_joint_vel = robot.data.joint_vel[:, :num_dof]
                
                # 정책 추론
                actions_p0 = policy_0(obs_for_policy).reshape(num_envs, -1)[:, :37]
                actions_p1 = policy_1(obs_for_policy).reshape(num_envs, -1)[:, :37]
                actions_p2 = policy_2(obs_for_policy).reshape(num_envs, -1)[:, :37]
                
                phase_steps += 1
                print_counter += 1

                current_quat = robot.data.root_state_w[0, 3:7]  # [W, X, Y, Z]
                pelvis_z = robot.data.root_state_w[0, 2].item() 

                # 모니터링 출력
                if print_counter % 50 == 0:
                    print(f"\n📊 [MONITORING | STEP {print_counter}] --------------------------------")
                    print(f"  ▪️ Phase: {current_phase[0].item()} | Pelvis Z: {pelvis_z:.4f} m | Quat W: {current_quat[0].item():.4f}")
                    print(f"  ▪️ Left Knee Pos: {current_joint_pos[0, joint_names.index('left_knee_joint')].item():.4f} rad")
                    print("-----------------------------------------------------------------------")
                
                # 타임라인 강제 스케줄러 (가드 조건 연동)
                if not is_phase_overridden:
                    if print_counter < 400:
                        current_phase[:] = 0
                    elif 400 <= print_counter < 1200:
                        # 상체가 대략 정렬되면 Phase 2로 조기 이양
                        if abs(current_quat[2].item()) < 0.20 and abs(current_quat[1].item()) < 0.20 and print_counter >= 700:
                            current_phase[:] = 2
                        else:
                            current_phase[:] = 1
                    else:
                        current_phase[:] = 2

                p_mode = current_phase[0].item()
                
                # 베이스 액션 선택
                if p_mode == 0:
                    actions = actions_p0 * 0.7
                elif p_mode == 1:
                    actions = actions_p1
                else:
                    actions = actions_p2

                # Phase 1, 2 보정 가드 블록 (수치 안정화 버전)
                if p_mode in [1, 2]:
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
                        
                        # 롤/요 축 잠금 유지
                        if "hip_roll" in name or "roll" in name or "yaw" in name:
                            final_actions[:, idx] = 0.0
                            continue
                            
                        if any(k in name for k in ["shoulder_pitch", "arm_pitch"]):
                            target_shoulder = -0.3 if not is_push_phase else -1.2 # 과도한 타격 방지
                            final_actions[:, idx] = final_actions[:, idx] * (1.0 - blend_ratio) + target_shoulder * blend_ratio
                            continue
                        if "elbow" in name:
                            target_elbow = 0.8 if not is_push_phase else 0.2
                            final_actions[:, idx] = final_actions[:, idx] * (1.0 - blend_ratio) + target_elbow * blend_ratio
                            continue
                            
                        # 🚨 [각도 현실화] 물리 한계를 때리지 않도록 안전 구역(Safe-zone) 타겟 설정
                        if "hip_pitch" in name:
                            # 웅크릴 때 1.0 (너무 꺾이지 않게), 푸쉬할 때 0.0 (과신전 -0.6 제거 -> 수직 상승 유도)
                            target_hip = 1.0 if not is_push_phase else 0.0
                            final_actions[:, idx] = final_actions[:, idx] * (1.0 - blend_ratio) + target_hip * blend_ratio
                            continue
                        if "knee" in name:
                            # 웅크릴 때 1.2 (하드 락업 방지), 푸쉬할 때 0.3 (과신전 -0.1 제거 -> 덤블링 방지)
                            target_knee = 1.2 if not is_push_phase else 0.3
                            final_actions[:, idx] = final_actions[:, idx] * (1.0 - blend_ratio) + target_knee * blend_ratio
                            continue
                        if "ankle_pitch" in name:
                            target_ankle = -0.2 if not is_push_phase else -0.1
                            final_actions[:, idx] = final_actions[:, idx] * (1.0 - blend_ratio) + target_ankle * blend_ratio
                            continue

                    actions = final_actions

                    # 안전 기립 탈출 게이트 조정
                    if current_quat[0].item() > 0.45 and pelvis_z > 0.28:
                        print(f"✨ [MARK] 복구 고도 확보 성공 ({pelvis_z:.3f}m). Phase 0 스쿼트 정착 모드로 이양.")
                        current_phase[:] = 0
                        update_env_phase(unwrapped_env, 0)
                        is_phase_overridden = True
                    
                    elif cycle_step == 0 and pelvis_z < 0.15:
                        phase_steps[:] = 0

                # ====================================================================
                # 🛡️ [핵심 치트키] 튕김 방지용 Delta-based Rate Limiter (안전 가드선)
                # ====================================================================
                if print_counter > 1:
                    action_delta = actions - prev_actions
                    # 1프레임당 최대 변화량을 ±0.12 rad로 엄격히 제한 (폭발/튕김 현상 원천 차단)
                    action_delta = torch.clamp(action_delta, -0.12, 0.12)
                    actions = prev_actions + action_delta

                # 클리핑 및 가중치 반영
                actions = torch.clamp(actions, -3.14, 3.14)
                final_applied_actions = actions * joint_weights
                
                prev_actions = actions.clone()
                
                # 스텝 실행
                obs_dict, _, _, _, _ = env.step(final_applied_actions)
                
                if print_counter >= MAX_SIM_STEPS:
                    print(f"\n⏱️ [SUCCESS] {MAX_SIM_STEPS} 스텝 완주 종료.")
                    break
    except Exception as e:
        import traceback; traceback.print_exc()
    finally:
        env.close(); simulation_app.close()

if __name__ == "__main__":
    main()