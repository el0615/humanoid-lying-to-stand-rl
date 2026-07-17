import argparse
import sys
import torch
import gymnasium as gym
import re
import numpy as np
from isaaclab.app import AppLauncher
import cli_args

# 1. 인자 처리 및 앱 실행
parser = argparse.ArgumentParser(description="G1 Phase Chaining: Weight-Guided Smart Tracking (37 DOF)")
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
            print("✅ [PHYSICS] Actuator Data 뷰를 통해 37개 전 축 관절 게인 강제 동기화 완료!")
        elif hasattr(robot, "root_physx_view") and hasattr(robot.root_physx_view, "set_gains"):
            robot.root_physx_view.set_gains(
                stiffness=np.full(robot.num_joints, 150.0, dtype=np.float32),
                damping=np.full(robot.num_joints, 25.0, dtype=np.float32),
                joint_indices=np.arange(robot.num_joints, dtype=np.int32)
            )
            print(f"✅ [PHYSICS] PhysX View를 통해 {robot.num_joints}개 관절에 모터 파워 주입 성공!")
    except Exception as e:
        print(f"⚠️ 게인 하드코딩 우회로 작동 중 예외 발생: {e}")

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

    target_dict_p0 = {"left_hip_pitch_joint": -1.6426, "right_hip_pitch_joint": -1.6426, "torso_joint": -0.0016} 
    target_pose_p0, mask_active_p0 = create_target_tensors(target_dict_p0)

    # --- [4. 제어 상태 변수 및 무게 중심 관절 가중치 초기화] ---
    obs_dict, _ = env.reset()
    current_phase = torch.zeros(num_envs, dtype=torch.long, device=device) 
    phase_steps = torch.zeros(num_envs, dtype=torch.float, device=device)
    
    # 뇌(Policy)들의 출력 결과물이 실시간 통합 매핑될 목표 텐서 버퍼
    policy_target_actions = torch.zeros((num_envs, num_dof), device=device)

    # ----------------------------------------------------------------------
    # ⚖️ [추가] 37개 관절 모터 스펙 및 무게 중심 맞춤형 가중치 마스크 빌드
    # ----------------------------------------------------------------------
    joint_weights = torch.ones(num_dof, device=device)
    for idx, name in enumerate(joint_names):
        if idx >= num_dof: break
        
        # 골반(Hip Pitch)과 무릎(Knee)은 무거운 상체를 일궈 세워야 하므로 대형 모터 파워(속도 마진) 2.5배 상향
        if "hip_pitch" in name:
            joint_weights[idx] = 2.5
        elif "knee" in name:
            joint_weights[idx] = 2.5
        
        # 발목 Pitch는 땅을 지탱하며 무게 중심 반작용을 흡수해야 하므로 1.8배 상향
        elif "ankle_pitch" in name:
            joint_weights[idx] = 1.8
            
        # 팔(Arm, Shoulder, Elbow), 손가락 및 Yaw 회전축은 기립 관성 폭발(튕김) 방지를 위해 0.5배로 제한
        elif any(keyword in name for keyword in ["arm", "shoulder", "yaw", "elbow"]):
            joint_weights[idx] = 0.5

    # 가중치 텐서를 환경 개수(num_envs) 크기만큼 확장 (배치 연산 최적화)
    joint_weights = joint_weights.repeat(num_envs, 1)

    # 기본 베이스 추종 델타 설정
    BASE_DELTA = 0.02
    env_max_delta = BASE_DELTA * joint_weights

    print_counter = 0
    MAX_SIM_STEPS = 500
    print(f"\n========== 🚀 Weight-Guided Smart Tracing System Online (37 DOF) ==========")
    
    try:
        while simulation_app.is_running():
            with torch.inference_mode():
                obs = obs_dict["policy"] 
                
                # 310차원 오버플로우 제로 패딩 방어선
                if obs.shape[-1] == 37:
                    padding_size = 310 - 37
                    padding = torch.zeros((obs.shape[0], padding_size), device=obs.device, dtype=obs.dtype)
                    obs_for_policy = torch.cat([obs, padding], dim=-1)
                else:
                    obs_for_policy = obs
                
                current_joint_pos = robot.data.joint_pos[:, :num_dof]
                current_joint_vel = robot.data.joint_vel[:, :num_dof]
                
                # ----------------------------------------------------------------------
                # 🧠 페이즈별 실시간 Policy 출력 계산 및 배선 복구
                # ----------------------------------------------------------------------
                actions_p0 = policy_0(obs_for_policy).reshape(num_envs, -1)[:, :num_dof]
                actions_p1 = policy_1(obs_for_policy).reshape(num_envs, -1)[:, :num_dof]
                actions_p2 = policy_2(obs_for_policy).reshape(num_envs, -1)[:, :num_dof]
                
                # 환경별 현재 페이즈에 맞는 실시간 뇌 출력 버퍼 매핑
                for env_id in range(num_envs):
                    p = current_phase[env_id].item()
                    if p == 0:
                        policy_target_actions[env_id] = actions_p0[env_id]
                    elif p == 1:
                        policy_target_actions[env_id] = actions_p1[env_id]
                    elif p == 2:
                        policy_target_actions[env_id] = actions_p2[env_id]
                
                error_p0 = torch.mean(torch.abs(current_joint_pos[:, mask_active_p0] - target_pose_p0[mask_active_p0]), dim=1)
                
                phase_steps += 1
                print_counter += 1

                # ----------------------------------------------------------------------
                # 🔄 연결 메커니즘 제어 로직 (시퀀싱 조건 완화 - 시간 기반 강제 전환)
                # ----------------------------------------------------------------------
                # PHASE 0 -> 1 : 오차(error_p0) 조건을 과감히 빼고, 80스텝이 지나면 무조건 상체 세우기로 전환!
                mask_0_to_1 = (current_phase == 0) & (phase_steps > 80)
                if mask_0_to_1.any():
                    current_phase[mask_0_to_1] = 1
                    update_env_phase(unwrapped_env, 1)
                    phase_steps[mask_0_to_1] = 0
                    print(f"🚩 [SWITCH] {print_counter}스텝: P0 >>> P1 강제 전환 (시간 초과 및 기립 시동)")

                # PHASE 1 -> 2 : 상체를 세운 뒤 150스텝이 지나면 무조건 직립 균형 모드로 전환!
                mask_1_to_2 = (current_phase == 1) & (phase_steps > 150)
                if mask_1_to_2.any():
                    current_phase[mask_1_to_2] = 2
                    update_env_phase(unwrapped_env, 2)
                    phase_steps[mask_1_to_2] = 0
                    print(f"🚩 [SWITCH] {print_counter}스텝: P1 >>> P2 강제 전환 (최종 직립 균형 제어)")

                # ----------------------------------------------------------------------
                # 🚨 Phase 2 하드코딩 관절 가이드라인 제거
                # ----------------------------------------------------------------------
                pass 

                # ----------------------------------------------------------------------
                # 🦾 가중치 기반 동적 Tracing (초기 탈출 파워 극대화)
                # ----------------------------------------------------------------------
                tracking_error = policy_target_actions - current_joint_pos
                
                # 💡 핵심 수정: 누워있거나 일어서는 중(P0, P1)에는 0.7444의 거대한 오차를 따라잡을 수 있도록
                # 델타 제한을 기존 0.02 ~ 0.05에서 -> 0.15로 대폭 늘려 모터가 풀 파워로 움직이게 합니다.
                if current_phase[0].item() < 2:
                    CURRENT_BASE = 0.15  # 바닥 탈출용 순간 폭발 파워
                else:
                    CURRENT_BASE = 0.03  # 서 있을 때의 정밀 제어 마진
                    
                env_max_delta = CURRENT_BASE * joint_weights

                clamped_delta = torch.max(torch.min(tracking_error, env_max_delta), -env_max_delta)
                final_actions = current_joint_pos + clamped_delta

                # ----------------------------------------------------------------------
                # 📊 실시간 PhysX 모니터링 출력 파이프라인 (100스텝 주기 콘솔 로그)
                # ----------------------------------------------------------------------
                if print_counter % 50 == 0:
                    current_quat = robot.data.root_state_w[0, 3:7]
                    mean_err = torch.mean(torch.abs(tracking_error[0])).item()
                    print(f"\n📊 [WEIGHTED TRACING | STEP {print_counter}] --------------------------------")
                    print(f"  ▪️ Current Phase (Env 0): {current_phase[0].item()} | Step: {phase_steps[0].item()}")
                    print(f"  ▪️ Pelvis Root Quat [W,X,Y,Z]: {current_quat.cpu().numpy().round(4)}")
                    print(f"  ▪️ Mean Tracking Error        : {mean_err:.4f} rad")
                    print("-----------------------------------------------------------------------")
                
                # ⚙️ 제어 액션 주입
                obs_dict, _, _, _, _ = env.step(final_actions)

                # 🛑 [자동 종료 선] 500 스텝 도달 시 자동 종료
                if print_counter >= MAX_SIM_STEPS:
                    print(f"\n⏱️ [종료] 목표치인 {MAX_SIM_STEPS} 스텝 계산 완료.")
                    break
#                 # ----------------------------------------------------------------------
#                 # 🔄 연결 메커니즘 제어 로직 (시퀀싱)
#                 # ----------------------------------------------------------------------
#                 # PHASE 0 -> 1
#                 mask_0_to_1 = (current_phase == 0) & (phase_steps > 80) & (error_p0 < 0.3)
#                 if mask_0_to_1.any():
#                     current_phase[mask_0_to_1] = 1
#                     update_env_phase(unwrapped_env, 1)
#                     phase_steps[mask_0_to_1] = 0
#                     print(f"🚩 [SWITCH] P0 >>> P1 (상체 세우기 동적 파워 가동)")

#                 # PHASE 1 -> 2
#                 mask_1_to_2 = (current_phase == 1) & (phase_steps > 150)
#                 if mask_1_to_2.any():
#                     current_phase[mask_1_to_2] = 2
#                     update_env_phase(unwrapped_env, 2)
#                     phase_steps[mask_1_to_2] = 0
                    
#                     # 골반 정렬 상태 강제 순간이동 및 충격 제어 보정
#                     root_states = robot.data.root_state_w[mask_1_to_2].clone()
#                     root_states[:, 2] = 0.72    # 골반 타겟 고도 상향
#                     root_states[:, 3] = 0.999   # W
#                     root_states[:, 4] = 0.0     # X
#                     root_states[:, 5] = 0.045   # Y (상체를 미세하게 뒤로 젖히는 기립 마진 피치 축)
#                     root_states[:, 6] = 0.0     # Z
#                     root_states[:, 7:13] = 0.0  # 속도 성분 소멸 안정화
                    
#                     robot.write_root_state_to_sim(root_states, env_ids=mask_1_to_2)
#                     print(f"🚩 [SWITCH] P1 >>> P2 (기립 밸런스 수직 축 전환 및 물리 안착)")

#                 # ----------------------------------------------------------------------
#                 # 🚨 Phase 2 특정 주요 기립 관절 가이드라인 유지
#                 # ----------------------------------------------------------------------
#                 if (current_phase == 2).any():
#                     mask_p2 = (current_phase == 2)
#                     for idx, name in enumerate(joint_names):
#                         if "hip_pitch" in name and idx < num_dof:
#                             policy_target_actions[mask_p2, idx] = 0.0  
#                         if "knee" in name and idx < num_dof:
#                             policy_target_actions[mask_p2, idx] = 0.5  
#                         if "ankle" in name and idx < num_dof:
#                             policy_target_actions[mask_p2, idx] = -0.2  

#                 # ----------------------------------------------------------------------
#                 # 🦾 [핵심 결합] 가중치 기반 Tracing & Error Correction (미세 오차 추종)
#                 # ----------------------------------------------------------------------
#                 # 1. 정책(뇌)이 원하는 출력값과 현재 실제 로봇 관절 각도 사이의 격차 계산
#                 tracking_error = policy_target_actions - current_joint_pos
                
#                 # 2. 무게 중심 및 모터 체급별 가중치 마스크(env_max_delta)를 반영하여 상한선 슬라이싱
#                 clamped_delta = torch.max(torch.min(tracking_error, env_max_delta), -env_max_delta)
                
#                 # 3. 실제 관절 각도 기반 안전 마진이 확보된 가속화 액션 빌드
#                 final_actions = current_joint_pos + clamped_delta

# # ----------------------------------------------------------------------
#                 # 📊 실시간 PhysX 모니터링 출력 파이프라인 (100스텝 주기 콘솔 로그)
#                 # ----------------------------------------------------------------------
#                 if print_counter % 100 == 0:
#                     current_quat = robot.data.root_state_w[0, 3:7]
#                     mean_err = torch.mean(torch.abs(tracking_error[0])).item()
#                     print(f"\n📊 [WEIGHTED TRACING | STEP {print_counter}] --------------------------------")
#                     print(f"  ▪️ Current Phase (Env 0): {current_phase[0].item()} | Step: {phase_steps[0].item()}")
#                     print(f"  ▪️ Pelvis Root Quat [W,X,Y,Z]: {current_quat.cpu().numpy().round(4)}")
#                     print(f"  ▪️ Mean Tracking Error        : {mean_err:.4f} rad")
#                     print("-----------------------------------------------------------------------")
                
#                 # ⚙️ 관절 제어가 반영된 실제 환경 물리 스텝 진행
#                 obs_dict, _, _, _, _ = env.step(final_actions)

#                 # 🛑 [밤샘 방지 안전선] 정확히 500 스텝을 다 돌면 루프 탈출 및 자동 종료
#                 if print_counter >= MAX_SIM_STEPS:
#                     print(f"\n⏱️ [SUCCESS] 목표치인 {MAX_SIM_STEPS} 스텝을 모두 채워 안전하게 종료합니다.")
#                     break


#                 obs_dict, _, _, _, _ = env.step(final_actions)

    except Exception as e:
        import traceback; traceback.print_exc()
    finally:
        env.close()
        simulation_app.close()

if __name__ == "__main__":
    main()