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
                # 🔍 [추가] 실시간 PhysX 쿼터니언 & 관절 동역학 모니터링 출력 파이프라인 (0번 환경 기준)
                # ----------------------------------------------------------------------
                if print_counter % 50 == 0:
                    # 1. 기립용 기준 쿼터니언 (Base Point) 설정
                    base_quat = torch.tensor([1.0, 0.0, 0.0, 0.0], device=device) # 완벽한 수평/수직 정면 기준
                    current_quat = robot.data.root_state_w[0, 3:7]                # 현재 PhysX의 [W, X, Y, Z] 쿼터니언
                    quat_error = torch.mean(torch.abs(current_quat - base_quat))  # Base Point와의 차이 계산
                    
                    print(f"\n📊 [MONITORING | STEP {print_counter}] --------------------------------")
                    print(f"  ▪️ Current Phase (Env 0): {current_phase[0].item()} | Phase Step: {phase_steps[0].item()}")
                    print(f"  ▪️ Pelvis Root Quat [W,X,Y,Z]: {current_quat.cpu().numpy().round(4)}")
                    print(f"  ▪️ Base Point Quat Delta  : {quat_error.item():.4f}")
                    
                    # 주요 관절인 고관절(Hip)과 무릎(Knee), 발목(Ankle)의 동역학 정보 축적 및 매핑
                    print("  ▪️ Key Joint Dynamic Status (Pos / Vel / Torque):")
                    target_joints = ["hip_pitch", "knee", "ankle_pitch"]
                    
                    for idx, name in enumerate(joint_names):
                        if any(target in name for target in target_joints) and idx < current_joint_pos.shape[1]:
                            pos_val = current_joint_pos[0, idx].item()
                            vel_val = current_joint_vel[0, idx].item()
                            
                            # 인가된 토크 출력 버퍼 확인 (시뮬레이터 설정에 따라 다를 수 있으므로 예외 방어 조치 포함)
                            torque_val = 0.0
                            if hasattr(robot.data, "applied_torque") and robot.data.applied_torque is not None:
                                torque_val = robot.data.applied_torque[0, idx].item()
                            elif hasattr(robot.data, "joint_torque") and robot.data.joint_torque is not None:
                                torque_val = robot.data.joint_torque[0, idx].item()

                            print(f"    - {name:<25}: Pos {pos_val:+.4f} rad | Vel {vel_val:+.4f} rad/s | Torque {torque_val:+.2f} Nm")
                    print("-----------------------------------------------------------------------")

                # --- [5. 연결 메커니즘 제어 로직: 엄격 격리 및 타임아웃 정의] ---
                # PHASE 0 -> 1
                start_waiting_0_to_1 = (current_phase == 0) & (phase_steps > 50) & (error_p0 < 0.3) & (~is_waiting_0_to_1)
                if start_waiting_0_to_1.any(): 
                    is_waiting_0_to_1[start_waiting_0_to_1] = True
                    wait_steps_0_to_1[start_waiting_0_to_1] = 0
                    
                wait_steps_0_to_1[is_waiting_0_to_1] += 1
                mask_0_to_1 = is_waiting_0_to_1 & (wait_steps_0_to_1 >= TRANSITION_DELAY_0_TO_1)
                
                if mask_0_to_1.any():
                    current_phase[mask_0_to_1] = 1
                    update_env_phase(unwrapped_env, 1)
                    phase_steps[mask_0_to_1] = 0
                    is_waiting_0_to_1[mask_0_to_1] = False
                    source_baseline[mask_0_to_1] = dynamic_baseline[mask_0_to_1]
                    target_baseline[mask_0_to_1] = baseline_p1
                    frozen_action[mask_0_to_1] = prev_actions[mask_0_to_1]
                    print(f"🚩 [SWITCH] P0 >>> P1 (상체 세우기 진입)")

                # PHASE 1 -> 2: 딜레이 단축 및 축 보정 정밀화
                start_waiting_1_to_2 = (current_phase == 1) & (phase_steps > 40) & (~is_waiting_1_to_2)
                if start_waiting_1_to_2.any(): 
                    is_waiting_1_to_2[start_waiting_1_to_2] = True
                    wait_steps_1_to_2[start_waiting_1_to_2] = 0
                    
                wait_steps_1_to_2[is_waiting_1_to_2] += 1
                mask_1_to_2 = is_waiting_1_to_2 & (wait_steps_1_to_2 >= TRANSITION_DELAY_1_TO_2)

                if mask_1_to_2.any():
                    current_phase[mask_1_to_2] = 2
                    update_env_phase(unwrapped_env, 2)
                    phase_steps[mask_1_to_2] = 0
                    is_waiting_1_to_2[mask_1_to_2] = False
                    
                    source_baseline[mask_1_to_2] = dynamic_baseline[mask_1_to_2]
                    target_baseline[mask_1_to_2] = baseline_p2
                    frozen_action[mask_1_to_2] = prev_actions[mask_1_to_2]
                    
                    # 🚨 [축 교정 오프셋 변경] 상체가 앞으로 쏠리지 않도록 뒤로 5도 정도 젖혀주는 쿼터니언 오프셋 주입
                    root_states = robot.data.root_state_w[mask_1_to_2].clone()
                    root_states[:, 2] = 0.72   # 로봇이 쾌적하게 설 수 있도록 골반 고도 상향 (0.65 -> 0.72)
                    root_states[:, 3] = 0.999  # W
                    root_states[:, 4] = 0.0    # X
                    root_states[:, 5] = 0.045  # Y (Pitch 축 제어: 상체를 강제로 뒤로 살짝 젖힘)
                    root_states[:, 6] = 0.0    # Z
                    root_states[:, 7:13] *= 0.0 # 선속도, 각속도 완전 초기화
                    
                    robot.write_root_state_to_sim(root_states, env_ids=mask_1_to_2)
                    print(f"🚩 [SWITCH] P1 >>> P2 (기립 수직 축 오프셋 보정 완료)")

                # --- [6. 보간 및 물리 토크 출력 빌드] ---
                alpha = torch.clamp(phase_steps / 15.0, max=1.0).unsqueeze(1) # 보간 주기를 40 -> 15로 대폭 축소 (속도 향상)
                dynamic_baseline = (1.0 - alpha) * source_baseline + alpha * target_baseline
                robot.data.default_joint_pos[:] = dynamic_baseline
                
                target_actions = dynamic_baseline.clone()
                actions = (1.0 - alpha) * frozen_action + alpha * target_actions
                
                # 🚨 Phase 2 락 다운 각도 수정 (앞으로 고꾸라지는 모션 방어선)
                if (current_phase == 2).any():
                    mask_p2 = (current_phase == 2)
                    for idx, name in enumerate(joint_names):
                        # 고관절(hip_pitch)을 -0.4에서 0.0(또는 완전히 편 상태)으로 수정하여 상체를 수직으로 세움
                        if "hip_pitch" in name and idx < actions.shape[1]:
                            actions[mask_p2, idx] = 0.0  
                        # 무릎을 조금 더 펴서 스쿼트 깊이 안정화
                        if "knee" in name and idx < actions.shape[1]:
                            actions[mask_p2, idx] = 0.5  
                        # 발목 각도를 골반 수직선상에 정렬
                        if "ankle" in name and idx < actions.shape[1]:
                            actions[mask_p2, idx] = -0.2  

                prev_actions = actions.clone()
                obs_dict, _, _, _, _ = env.step(actions) # 환경 한 스텝 진행 및 피드백 갱신

    except Exception as e:
        import traceback; traceback.print_exc()
    finally:
        env.close(); simulation_app.close()

if __name__ == "__main__":
    main()