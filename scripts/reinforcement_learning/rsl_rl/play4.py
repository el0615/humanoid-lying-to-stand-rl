import argparse
import sys
import torch
import gymnasium as gym
import re
import numpy as np
from isaaclab.app import AppLauncher
import cli_args

# 1. 인자 처리 및 앱 실행
parser = argparse.ArgumentParser(description="G1 Phase Chaining: Torque Continuity Match")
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
    """jang5.py 환경 설정에 phase 값을 안전하게 주입합니다."""
    if hasattr(env, "cfg"):
        env.cfg.phase = phase_val
    if hasattr(env, "phase"):
        env.phase = phase_val

@hydra_task_config(args_cli.task, "rsl_rl_cfg_entry_point")
def main(env_cfg, agent_cfg):
    env_cfg.scene.num_envs = args_cli.num_envs
    env_cfg.phase = 0  # 초기 설정
    
    env = gym.make(args_cli.task, cfg=env_cfg)
    unwrapped_env = env.unwrapped
    device = unwrapped_env.device
    num_envs = unwrapped_env.num_envs
    robot = unwrapped_env.scene["robot"]
    act_dim = unwrapped_env.action_manager.total_action_dim

    # --- 2. 정책(Policy) 로드 ---
    try:
        policy_0 = torch.jit.load("logs/rsl_rl/g1_flat/lie/exported/policy.pt").to(device)
        policy_1 = torch.jit.load("logs/rsl_rl/g1_flat/ready/exported/policy.pt").to(device)
        policy_2 = torch.jit.load("logs/rsl_rl/g1_flat/stand/exported/policy.pt").to(device)
        print("✅ Phase 0, 1, 2 정책 모두 로드 완료")
    except Exception as e:
        print(f"❌ 정책 로드 실패: {e}"); return

    # --- 3. 타겟 및 Baseline 텐서 초기화 ---
    joint_names = robot.joint_names
    
    def create_target_tensors(target_dict):
        target_pose = torch.zeros(len(joint_names), device=device)
        mask_active = torch.zeros(len(joint_names), dtype=torch.bool, device=device)
        for i, name in enumerate(joint_names):
            for key, val in target_dict.items():
                if key in name or re.match(key, name):
                    target_pose[i] = val
                    mask_active[i] = True
        return target_pose, mask_active

    # Baseline 데이터 (jang5.py와 싱크 최적화)
    target_dict_p0 = {"left_hip_pitch_joint": -1.6426, "right_hip_pitch_joint": -1.6426, "torso_joint": -0.0016} 
    baseline_dict_p1 = {"left_hip_pitch_joint": -1.6461, "right_hip_pitch_joint": -1.6426, "torso_joint": -0.0016}
    # baseline_dict_p2 = {"left_hip_pitch_joint": -1.850, "right_hip_pitch_joint": -1.9837, "torso_joint": 0.0286}
    # --- 3. 타겟 및 Baseline 텐서 초기화 부분 ---
    # baseline_dict_p2를 아래와 같이 수정 (상체 각도 조절)
    baseline_dict_p2 = {
        "left_hip_pitch_joint": -1.85,   # 기존 -2.00에서 살짝 줄여서 덜 숙이게 함
        "right_hip_pitch_joint": -1.85, 
        "torso_joint": -0.15,            # 음수 값을 주어 상체를 뒤로 살짝 젖힘 (기존 0.02)
        "knee": 0.45, 
        "ankle_pitch": -0.25
}
    target_pose_p0, mask_active_p0 = create_target_tensors(target_dict_p0)
    baseline_p0 = target_pose_p0.clone()
    baseline_p1, _ = create_target_tensors(baseline_dict_p1)
    baseline_p2, _ = create_target_tensors(baseline_dict_p2)

    # --- 4. 상태 관리 변수 ---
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

    # 파라미터 세팅
    TRANSITION_DELAY_0_TO_1 = 60.0
    TRANSITION_DELAY_1_TO_2 = 200.0
    BLEND_STEPS = 120.0  # 부드러운 전환을 위해 증가

    print(f"\n========== 🚀 G1 Chaining System Online ==========")

    try:
        while simulation_app.is_running():
            with torch.inference_mode():
                obs = obs_dict["policy"] 
                current_joint_pos = robot.data.joint_pos
                current_joint_vel = robot.data.joint_vel
                
                # 정책 예측
                actions_p0 = policy_0(obs).reshape(num_envs, -1)
                actions_p1 = policy_1(obs).reshape(num_envs, -1)
                actions_p2 = policy_2(obs).reshape(num_envs, -1)
                
                # 에러 계산
                error_p0 = torch.mean(torch.abs(current_joint_pos[:, mask_active_p0] - target_pose_p0[mask_active_p0]), dim=1)
                vel_error = torch.mean(torch.abs(current_joint_vel), dim=1)
                
                phase_steps += 1

                # --- [PHASE 0 -> 1] ---
                start_waiting_0_to_1 = (current_phase == 0) & (error_p0 < 0.3) & (vel_error < 1.2) & (~is_waiting_0_to_1)
                if start_waiting_0_to_1.any():
                    is_waiting_0_to_1[start_waiting_0_to_1] = True
                    print(f"🕒 [Env {torch.where(start_waiting_0_to_1)[0][0].item()}] P0 Ready -> Waiting...")

                wait_steps_0_to_1[is_waiting_0_to_1] += 1
                mask_0_to_1 = is_waiting_0_to_1 & (wait_steps_0_to_1 >= TRANSITION_DELAY_0_TO_1)
                
                if mask_0_to_1.any():
                    current_phase[mask_0_to_1] = 1
                    update_env_phase(unwrapped_env, 1)
                    phase_steps[mask_0_to_1] = 0
                    is_waiting_0_to_1[mask_0_to_1] = False
                    # 상태 박제
                    source_baseline[mask_0_to_1] = dynamic_baseline[mask_0_to_1]
                    target_baseline[mask_0_to_1] = baseline_p1
                    frozen_action[mask_0_to_1] = prev_actions[mask_0_to_1]
                    print(f"🚩 [SWITCH] P0 >>> P1 (L-Sit Start)")

                # --- [PHASE 1 -> 2] ---
                start_waiting_1_to_2 = (current_phase == 1) & (phase_steps > 100) & (vel_error < 0.3) & (~is_waiting_1_to_2)
                if start_waiting_1_to_2.any():
                    is_waiting_1_to_2[start_waiting_1_to_2] = True
                    print(f"🕒 [Env {torch.where(start_waiting_1_to_2)[0][0].item()}] P1 Ready -> Stand Prep...")

                wait_steps_1_to_2[is_waiting_1_to_2] += 1
                mask_1_to_2 = is_waiting_1_to_2 & (wait_steps_1_to_2 >= TRANSITION_DELAY_1_TO_2)

                if mask_1_to_2.any():
                    current_phase[mask_1_to_2] = 2
                    update_env_phase(unwrapped_env, 2)
                    phase_steps[mask_1_to_2] = 0
                    is_waiting_1_to_2[mask_1_to_2] = False
                    
                    # 상태 박제
                    source_baseline[mask_1_to_2] = dynamic_baseline[mask_1_to_2]
                    target_baseline[mask_1_to_2] = baseline_p2
                    frozen_action[mask_1_to_2] = prev_actions[mask_1_to_2]
                    
                    # [수정된 부분] AttributeError 해결: robot 객체에서 직접 호출
                    # root_state_w는 [pos(3) + quat(4) + lin_vel(3) + ang_vel(3)] = 13개 차원입니다.
                    root_states = robot.data.root_state_w[mask_1_to_2].clone()
                    root_states[:, 2] += 0.05  # 엉덩이 끼임 방지 (5cm)
                    
                    # Isaac Lab 최신 API에 맞춘 호출 방식
                    robot.write_root_state_to_sim(root_states, env_ids=mask_1_to_2)
                    
                    print(f"🚩 [SWITCH] P1 >>> P2 (Stand Up Start)")

                # --- [보간 및 액션 적용] ---
                alpha = torch.clamp(phase_steps / BLEND_STEPS, max=1.0).unsqueeze(1)
                
                # Baseline 보간
                dynamic_baseline = (1.0 - alpha) * source_baseline + alpha * target_baseline
                robot.data.default_joint_pos[:] = dynamic_baseline
                
                # 타겟 정책 선택
                target_actions = actions_p0.clone()
                target_actions = torch.where((current_phase == 1).unsqueeze(1), actions_p1, target_actions)
                target_actions = torch.where((current_phase >= 2).unsqueeze(1), actions_p2, target_actions)

                # 최종 액션 (박제된 액션 -> 새 정책 액션)
                actions = (1.0 - alpha) * frozen_action + alpha * target_actions
                if (current_phase == 2).any():
                    mask_p2 = (current_phase == 2)
                    # 기립 시작 후 50스텝(약 1초) 동안만 작동
                    is_boosting = mask_p2 & (phase_steps < 50)
                    if is_boosting.any():
                        # 무릎(knee)과 상체(torso) 인덱스 확보
                        knee_indices = [i for i, n in enumerate(joint_names) if "knee" in n]
                        torso_indices = [i for i, n in enumerate(joint_names) if "torso" in n]
                        
                        # 1. 무릎을 강제로 더 펴줍니다 (가속도 부여)
                        if knee_indices:
                            actions[is_boosting, knee_indices[0]] += 0.2
                            actions[is_boosting, knee_indices[1]] += 0.2
                        
                        # 2. 상체가 앞으로 쏠리지 않게 뒤로 확 젖힙니다 (무게중심 뒤로)
                        if torso_indices:
                            actions[is_boosting, torso_indices[0]] -= 0.3
                prev_actions = actions.clone()

                # 스텝 실행
                obs_dict, _, terminated, truncated, _ = env.step(actions)

                # --- [리셋 처리] ---
                resets = (terminated | truncated).nonzero(as_tuple=True)[0]
                if len(resets) > 0:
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
                    # 리셋 로그는 너무 잦을 수 있어 생략 가능

    except Exception as e:
        import traceback; traceback.print_exc()
    finally:
        env.close(); simulation_app.close()

if __name__ == "__main__":
    main()