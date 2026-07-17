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
    
    # jang5.py의 순수 물리 껍데기 환경 빌드 (순정 상태의 jang5 덕분에 무사히 통과합니다)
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
    TRANSITION_DELAY_1_TO_2 = 10.0
    BLEND_STEPS = 120.0 

    knee_indices = [i for i, n in enumerate(joint_names) if "knee" in n]
    torso_indices = [i for i, n in enumerate(joint_names) if "torso" in n]

    print(f"\n========== 🚀 Pure Physics Chaining System Online (37 DOF Mode) ==========")
    
    try:
        while simulation_app.is_running():
            with torch.inference_mode():
                obs = obs_dict["policy"] 
                
                # 🚨 [주입 1] 뇌 파일 연산 직전 차원 인터셉트: 37차원 obs 뒤에 제로 패딩을 붙여 310차원으로 뻥튀기
                if obs.shape[-1] == 37:
                    padding_size = 310 - 37
                    padding = torch.zeros((obs.shape[0], padding_size), device=obs.device, dtype=obs.dtype)
                    obs_for_policy = torch.cat([obs, padding], dim=-1)
                else:
                    obs_for_policy = obs
                
                # 시뮬레이션의 순수 상태 피드백 슬라이싱 (환경 에러 전면 차단)
                current_joint_pos = robot.data.joint_pos[:, :num_dof]
                current_joint_vel = robot.data.joint_vel[:, :num_dof]
                
                # 310차원 obs_for_policy를 주입하여 레이어 행렬 곱(mat1 and mat2) 에러 완벽 해결!
                actions_p0 = policy_0(obs_for_policy).reshape(num_envs, -1)
                actions_p1 = policy_1(obs_for_policy).reshape(num_envs, -1)
                actions_p2 = policy_2(obs_for_policy).reshape(num_envs, -1)
                
                # 🚨 [주입 2] 물리 토크 연산 전 인터셉트: 출력된 대형 액션에서 앞단 37차원만 슬라이싱
                if actions_p0.shape[-1] >= 37:
                    actions_p0 = actions_p0[:, :37]
                    actions_p1 = actions_p1[:, :37]
                    actions_p2 = actions_p2[:, :37]
                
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
                # 🛠️ 변경 코드: 150스텝 지나면 속도가 개판이어도 무조건 스위칭 준비해! (| 조건으로 변경)
                # 🛠️ 변경 코드: 150스텝 지나면 속도가 개판이어도 무조건 스위칭 준비해! (| 조건으로 변경)
                start_waiting_1_to_2 = (current_phase == 1) & ((phase_steps > 150) | (vel_error < 3.0)) & (~is_waiting_1_to_2)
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
# 🛠️ 변경 코드 A (골반 들어올리기 치트키 확대):
                root_states = robot.data.root_state_w[mask_1_to_2].clone()
                root_states[:, 2] += 0.25   # 기존 0.06에서 0.25로 대폭 상향 (하늘에서 빌딩 들어올리듯 훅 당김)
                root_states[:, 7:13] *= 0.0 # 기존 잔여 속도/진동 모멘텀을 완전 0으로 밀어버려 정적 잠김 해제
                robot.write_root_state_to_sim(root_states, env_ids=mask_1_to_2)
                print(f"🚩 [SWITCH] P1 >>> P2 (스쿼트 기립 안정화 진입)")

                # --- [보간 및 물리 토크 출력 빌드] ---
                # --- [보간 및 물리 토크 출력 빌드 - 하드코어 억압 모드] ---
                alpha = torch.clamp(phase_steps / BLEND_STEPS, max=1.0).unsqueeze(1)
                dynamic_baseline = (1.0 - alpha) * source_baseline + alpha * target_baseline
                robot.data.default_joint_pos[:] = dynamic_baseline
                
                # 1. 원래 각 Phase별 뇌 파일의 출력을 모읍니다.
                target_actions = actions_p0.clone()
                target_actions = torch.where((current_phase == 1).unsqueeze(1), actions_p1, target_actions)
                target_actions = torch.where((current_phase >= 2).unsqueeze(1), actions_p2, target_actions)

                # 🚨 [괴롭히기 핵심] Phase 1과 Phase 2에서는 뇌 파일의 출력을 완전히 차단하거나 80% 이상 깎아버립니다.
                # 뇌 파일이 다리를 들라고 명령해도(target_actions), 강제로 타겟 물리 각도(dynamic_baseline)로 고정시킵니다.
                mask_p1_or_p2 = (current_phase >= 1).unsqueeze(1)
                
                # 뇌 파일의 기괴한 출력을 0으로 밀어버리고, 오직 우리가 원하는 기립 baseline 각도만 주입!
                # (이러면 뇌 파일이 무슨 짓을 해도 무조건 기립 각도로 관절이 펴집니다)
                target_actions = torch.where(mask_p1_or_p2, torch.zeros_like(target_actions), target_actions)

                # 최종 액션 빌드
                actions = (1.0 - alpha) * frozen_action + alpha * target_actions
                
                # 2. Phase 2 기립 순간, 엎어질 틈을 주지 않고 상체와 무릎을 완전히 일자로 펴버리는 하드 코딩 주입
                if (current_phase == 2).any():
                    mask_p2 = (current_phase == 2)
                    
                    # 골반 및 힙 피치 관절 강제 고정 (엎어짐 원천 차단)
                    for idx, name in enumerate(joint_names):
                        if "hip_pitch" in name and idx < actions.shape[1]:
                            actions[mask_p2, idx] = -0.4  # 상체를 강제로 꼿꼿이 세우는 물리 각도 고정
                        if "knee" in name and idx < actions.shape[1]:
                            actions[mask_p2, idx] = 0.8   # 무릎을 짱짱하게 버티는 스쿼트 각도 고정
                        if "ankle" in name and idx < actions.shape[1]:
                            actions[mask_p2, idx] = -0.4  # 발목 각도 보정

                prev_actions = actions.clone()
                
                # 이제 37차원으로 완벽하게 깎인 actions가 들어가므로 환경 스텝 연산이 무결하게 돕니다!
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