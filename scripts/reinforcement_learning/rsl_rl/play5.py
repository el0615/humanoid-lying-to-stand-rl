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
    
    # jang5.py의 순수 물리 껍데기 환경 빌드
    env = gym.make(args_cli.task, cfg=env_cfg)
    unwrapped_env = env.unwrapped
    device = unwrapped_env.device
    num_envs = unwrapped_env.num_envs
    robot = unwrapped_env.scene["robot"]
    
    # RL 정책 네트워크가 출력하는 실제 액션 차원 (37차원)
    act_dim = unwrapped_env.action_manager.total_action_dim 
    num_dof = act_dim 

    # --- [1. Gain 설정 강제 동기화] ---
    stiffness_values = torch.full((num_dof,), 150.0, device=device)
    damping_values = torch.full((num_dof,), 25.0, device=device)
    
    try:
        # USD 에셋 구동축 범위 내에서 물리 엔진 게인 주입
        apply_range = range(min(robot.num_joints, num_dof))
        robot.set_joint_stiffness(stiffness_values[apply_range], joint_ids=apply_range)
        robot.set_joint_damping(damping_values[apply_range], joint_ids=apply_range)
        print(f"✅ [PHYSICS] 게인 설정 완료: 총 {len(apply_range)}개 관절 제어축 매핑됨.")
    except Exception as e:
        print(f"⚠️ 게인 설정 스킵: {e}")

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

    # 기립 판단을 위한 Baseline 물리 각도 정보만 유지
    target_dict_p0 = {"left_hip_pitch_joint": -1.6426, "right_hip_pitch_joint": -1.6426, "torso_joint": -0.0016} 
    baseline_dict_p1 = {"left_hip_pitch_joint": -1.6461, "right_hip_pitch_joint": -1.6426, "torso_joint": -0.0016}
    baseline_dict_p2 = {
        "left_hip_pitch_joint": -1.85, "right_hip_pitch_joint": -1.85, 
        "torso_joint": -0.15, "knee": 0.45, "ankle_pitch": -0.25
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

    TRANSITION_DELAY_0_TO_1 = 60.0
    TRANSITION_DELAY_1_TO_2 = 200.0
    BLEND_STEPS = 120.0 

    knee_indices = [i for i, n in enumerate(joint_names) if "knee" in n]
    torso_indices = [i for i, n in enumerate(joint_names) if "torso" in n]

    print(f"\n========== 🚀 Pure Physics Chaining System Online (37 DOF Mode) ==========")
    
    try:
        while simulation_app.is_running():
            with torch.inference_mode():
                obs = obs_dict["policy"] 
                
                # 시뮬레이션의 순수 상태 피드백 슬라이싱 (환경 에러 전면 차단)
                current_joint_pos = robot.data.joint_pos[:, :num_dof]
                current_joint_vel = robot.data.joint_vel[:, :num_dof]
                
                # 37차원 액션 출력 예측
                actions_p0 = policy_0(obs).reshape(num_envs, -1)
                actions_p1 = policy_1(obs).reshape(num_envs, -1)
                actions_p2 = policy_2(obs).reshape(num_envs, -1)
                
                error_p0 = torch.mean(torch.abs(current_joint_pos[:, mask_active_p0] - target_pose_p0[mask_active_p0]), dim=1)
                vel_error = torch.mean(torch.abs(current_joint_vel), dim=1)
                
                phase_steps += 1

                # --- [연결 메커니즘 제어 로직: 오직 관절 데이터로만 판단] ---
                # PHASE 0 -> 1
                start_waiting_0_to_1 = (current_phase == 0) & (error_p0 < 0.3) & (vel_error < 1.2) & (~is_waiting_0_to_1)
                if start_waiting_0_to_1.any(): is_waiting_0_to_1[start_waiting_0_to_1] = True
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

                # PHASE 1 -> 2
                start_waiting_1_to_2 = (current_phase == 1) & (phase_steps > 120) & (vel_error < 0.25) & (~is_waiting_1_to_2)
                if start_waiting_1_to_2.any(): is_waiting_1_to_2[start_waiting_1_to_2] = True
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
                    
                    # 물리 기립 모멘텀 보정 오프셋 적용
                    root_states = robot.data.root_state_w[mask_1_to_2].clone()
                    root_states[:, 2] += 0.06 
                    root_states[:, 7:13] *= 0.2 
                    robot.write_root_state_to_sim(root_states, env_ids=mask_1_to_2)
                    print(f"🚩 [SWITCH] P1 >>> P2 (스쿼트 기립 안정화 진입)")

                # --- [보간 및 물리 토크 출력 빌드] ---
                alpha = torch.clamp(phase_steps / BLEND_STEPS, max=1.0).unsqueeze(1)
                dynamic_baseline = (1.0 - alpha) * source_baseline + alpha * target_baseline
                robot.data.default_joint_pos[:] = dynamic_baseline
                
                target_actions = actions_p0.clone()
                target_actions = torch.where((current_phase == 1).unsqueeze(1), actions_p1, target_actions)
                target_actions = torch.where((current_phase >= 2).unsqueeze(1), actions_p2, target_actions)

                actions = (1.0 - alpha) * frozen_action + alpha * target_actions
                
                # 기립 순간 무릎/상체 부스팅
                if (current_phase == 2).any():
                    mask_p2 = (current_phase == 2)
                    is_boosting = mask_p2 & (phase_steps < 70) 
                    if is_boosting.any():
                        for idx in knee_indices:
                            if idx < actions.shape[1]: actions[is_boosting, idx] += 0.25
                        for idx in torso_indices:
                            if idx < actions.shape[1]: actions[is_boosting, idx] -= 0.15 

                prev_actions = actions.clone()
                obs_dict, _, terminated, truncated, _ = env.step(actions)

                # 자동 강제 리셋 (Terminations가 꺼졌으므로, 일정 시간 구동 후 안전 자동 루프 처리)
                if (phase_steps > 800).any():
                    resets = (phase_steps > 800).nonzero(as_tuple=True)[0]
                    current_phase[resets] = 0
                    update_env_phase(unwrapped_env, 0)
                    phase_steps[resets] = 0
                    is_waiting_0_to_1[resets] = False
                    is_waiting_1_to_2[resets] = False
                    wait_steps_0_to_1[resets] = 0
                    wait_steps_1_to_2[resets] = 0
                    source_baseline[resets] = baseline_p0
                    target_baseline[resets] = baseline_p0
                    dynamic_baseline[resets] = baseline_p0
                    robot.data.default_joint_pos[resets] = baseline_p0
                    frozen_action[resets] = 0.0
                    prev_actions[resets] = 0.0

    except Exception as e:
        import traceback; traceback.print_exc()
    finally:
        env.close(); simulation_app.close()

if __name__ == "__main__":
    main()