import argparse
import sys
import torch
import gymnasium as gym
import re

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

@hydra_task_config(args_cli.task, "rsl_rl_cfg_entry_point")
def main(env_cfg, agent_cfg):
    env_cfg.scene.num_envs = args_cli.num_envs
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

    # 기존 데이터 (생략 없이 사용)
    target_dict_p0 = {"left_hip_pitch_joint": -1.6426, "right_hip_pitch_joint": -1.6426, "torso_joint": -0.0016} 
    baseline_dict_p1 = {"left_hip_pitch_joint": -1.6461, "right_hip_pitch_joint": -1.6426, "torso_joint": -0.0016}
    baseline_dict_p2 = {"left_hip_pitch_joint": -2.0061, "right_hip_pitch_joint": -1.9837, "torso_joint": 0.0286}

    target_pose_p0, mask_active_p0 = create_target_tensors(target_dict_p0)
    baseline_p0 = target_pose_p0 
    baseline_p1, _ = create_target_tensors(baseline_dict_p1)
    baseline_p2, _ = create_target_tensors(baseline_dict_p2)

    # --- 4. 상태 및 🌟 힘 연속성(Torque Continuity) 관리 변수 ---
    obs_dict, _ = env.reset()
    current_phase = torch.zeros(num_envs, dtype=torch.long, device=device) 
    phase_steps = torch.zeros(num_envs, dtype=torch.float, device=device)
    
    # [핵심] 영점(Baseline)과 액션을 각 환경별로 관리
    dynamic_baseline = baseline_p0.clone().repeat(num_envs, 1)
    source_baseline = baseline_p0.clone().repeat(num_envs, 1)
    target_baseline = baseline_p0.clone().repeat(num_envs, 1)
    
    frozen_action = torch.zeros((num_envs, act_dim), device=device) # 전환 순간의 액션 박제용
    prev_actions = torch.zeros((num_envs, act_dim), device=device)

    is_waiting_0_to_1 = torch.zeros(num_envs, dtype=torch.bool, device=device)
    wait_steps_0_to_1 = torch.zeros(num_envs, dtype=torch.float, device=device)
    
    # 파라미터 세팅
    TRANSITION_DELAY = 50.0   # 자세를 잡고 버티는 시간
    BLEND_STEPS = 15.0        # 🔥 영점과 액션이 서서히 바뀌는 시간 (힘 매칭 구간)

    print(f"\n========== 🚀 G1 Chaining 가동 (Torque/Force Matching 적용) ==========")

    step_count = 0
    try:
        while simulation_app.is_running():
            with torch.inference_mode():
                obs = obs_dict["policy"] 
                current_joint_pos = robot.data.joint_pos
                current_joint_vel = robot.data.joint_vel
                
                # 각 정책의 Raw 예측값
                actions_p0 = policy_0(obs).reshape(num_envs, -1)
                actions_p1 = policy_1(obs).reshape(num_envs, -1)
                actions_p2 = policy_2(obs).reshape(num_envs, -1)
                
                error_p0 = torch.mean(torch.abs(current_joint_pos[:, mask_active_p0] - target_pose_p0[mask_active_p0]), dim=1)
                vel_error = torch.mean(torch.abs(current_joint_vel), dim=1)
                
                phase_steps += 1

                # --- 🚨 1. 페이즈 전환 및 상태 박제(Freeze) ---
                start_waiting = (current_phase == 0) & (error_p0 < 0.3) & (vel_error < 1.2) & (~is_waiting_0_to_1)
                if start_waiting.any():
                    is_waiting_0_to_1[start_waiting] = True
                    print(f"🕒 [Env {torch.where(start_waiting)[0][0].item()}] 자세 안정화. {TRANSITION_DELAY}스텝 대기 시작...")

                wait_steps_0_to_1[is_waiting_0_to_1] += 1

                mask_0_to_1 = is_waiting_0_to_1 & (wait_steps_0_to_1 >= TRANSITION_DELAY)
                if mask_0_to_1.any():
                    current_phase[mask_0_to_1] = 1
                    phase_steps[mask_0_to_1] = 0
                    is_waiting_0_to_1[mask_0_to_1] = False
                    wait_steps_0_to_1[mask_0_to_1] = 0
                    
                    # 🔥 [힘의 일치 핵심]: 넘어가는 순간의 영점과 액션을 출발점으로 박제
                    source_baseline[mask_0_to_1] = dynamic_baseline[mask_0_to_1]
                    target_baseline[mask_0_to_1] = baseline_p1
                    frozen_action[mask_0_to_1] = prev_actions[mask_0_to_1]
                    print(f"🚩 [Switch] Phase 1 진입. 토크 연속 보간(Torque Continuity Interpolation) 시작.")

                # (Phase 1 -> 2 예시 조건)
                mask_1_to_wait = (current_phase == 1) & (phase_steps > 150) 
                if mask_1_to_wait.any():
                    current_phase[mask_1_to_wait] = 2
                    phase_steps[mask_1_to_wait] = 0
                    source_baseline[mask_1_to_wait] = dynamic_baseline[mask_1_to_wait]
                    target_baseline[mask_1_to_wait] = baseline_p2
                    frozen_action[mask_1_to_wait] = prev_actions[mask_1_to_wait]

                # --- 🚨 2. 영점(Baseline)과 액션(Action)의 듀얼 보간 ---
                # 보간 계수 (0.0 ~ 1.0)
                alpha = torch.clamp(phase_steps / BLEND_STEPS, max=1.0).unsqueeze(1)
                
                # ① 로봇의 영점(default_joint_pos)을 아주 부드럽게 이동시킴
                dynamic_baseline = (1.0 - alpha) * source_baseline + alpha * target_baseline
                robot.data.default_joint_pos[:] = dynamic_baseline
                
                # ② 현재 적용할 정책 액션 선택
                target_actions = actions_p0.clone()
                target_actions = torch.where((current_phase == 1).unsqueeze(1), actions_p1, target_actions)
                target_actions = torch.where((current_phase >= 2).unsqueeze(1), actions_p2, target_actions)

                # ③ 액션도 박제된 값에서 새로운 정책 값으로 서서히 이동
                # (alpha가 0일 때는 완전히 이전 페이즈의 힘을 그대로 내게 됨)
                actions = (1.0 - alpha) * frozen_action + alpha * target_actions

                prev_actions = actions.clone()

                # 시뮬레이션 진행
                obs_dict, _, terminated, truncated, _ = env.step(actions)

                # --- 3. 리셋 처리 시 초기화 ---
                resets = (terminated | truncated).nonzero(as_tuple=True)[0]
                if len(resets) > 0:
                    current_phase[resets] = 0
                    phase_steps[resets] = 0
                    is_waiting_0_to_1[resets] = False
                    wait_steps_0_to_1[resets] = 0
                    
                    # 리셋 시 완전 초기화
                    source_baseline[resets] = baseline_p0
                    target_baseline[resets] = baseline_p0
                    dynamic_baseline[resets] = baseline_p0
                    robot.data.default_joint_pos[resets] = baseline_p0
                    
                    frozen_action[resets] = 0.0
                    prev_actions[resets] = 0.0
                
                step_count += 1

    except Exception as e:
        import traceback; traceback.print_exc()
    finally:
        env.close(); simulation_app.close()

if __name__ == "__main__":
    main()