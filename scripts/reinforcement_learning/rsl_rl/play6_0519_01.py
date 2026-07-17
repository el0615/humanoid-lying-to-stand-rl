import argparse
import sys
import torch
import gymnasium as gym
import numpy as np
import re
from isaaclab.app import AppLauncher
import cli_args

# 1. 인자 처리 및 앱 실행
parser = argparse.ArgumentParser(description="G1 Phase Chaining: Policy-Guided Physics Tracking (37 DOF)")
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
    env_cfg.phase = 0  
    
    env = gym.make(args_cli.task, cfg=env_cfg)
    unwrapped_env = env.unwrapped
    device = unwrapped_env.device
    num_envs = unwrapped_env.num_envs
    robot = unwrapped_env.scene["robot"]
    num_dof = unwrapped_env.action_manager.total_action_dim 

    # --- [1. Gain 설정 강제 동기화] ---
    try:
        if hasattr(robot, "data") and hasattr(robot.data, "actuator_stiffness") and robot.data.actuator_stiffness is not None:
            robot.data.actuator_stiffness[:] = 150.0
            robot.data.actuator_damping[:] = 25.0
        print("✅ [PHYSICS] 관절 게인(P=150, D=25) 동기화 완료")
    except Exception as e:
        print(f"⚠️ 게인 우회 주입 중 예외 발생: {e}")

    # --- [2. 🧠 학습된 정책(Policy) 파일 로드] ---
    try:
        policy_0 = torch.jit.load("logs/rsl_rl/g1_flat/lie/exported/policy.pt").to(device)
        policy_1 = torch.jit.load("logs/rsl_rl/g1_flat/ready/exported/policy.pt").to(device)
        policy_2 = torch.jit.load("logs/rsl_rl/g1_flat/stand/exported/policy.pt").to(device)
        print("✅ [POLICY] Phase 0, 1, 2 모든 뇌(Policy) 파일 정상 로드 완료.")
    except Exception as e:
        print(f"❌ [POLICY] 정책 로드 실패 (파일 경로를 확인하세요): {e}")
        env.close()
        simulation_app.close()
        return

    # --- [3. 제어 상태 변수 정의] ---
    env.reset()
    current_phase = torch.zeros(num_envs, dtype=torch.long, device=device) 
    
    actions = torch.zeros((num_envs, num_dof), device=device)
    target_actions = torch.zeros((num_envs, num_dof), device=device)

    # 상태 전환 조건용 타이머 (각 페이즈별로 최소 유지 타임스텝 제공)
    phase_timers = torch.zeros(num_envs, device=device)

    # ⚠️ [물리 제어 핵심] 한 프레임당 최대 관절 변화량 제한
    # PPO가 주는 명령이 물리 엔진을 터뜨리지 않도록 필터링하는 방어선입니다.
    MAX_DELTA = 0.03 

    print("🚨 [ENGINE OVERRIDE] PPO Policy 가이드 기반 피드백 추종 제어 시작")
    
    try:
        while simulation_app.is_running():
            with torch.inference_mode():
                # 관찰값 버퍼 실시간 최신화
                if hasattr(unwrapped_env, "_refresh_buffered_data"):
                    unwrapped_env._refresh_buffered_data()
                
                phase_timers += 1

                # ----------------------------------------------------------------------
                # 🔄 PPO 기반 자연스러운 페이즈 시퀀싱 (시간 스텝 기준 상향 보전)
                # ----------------------------------------------------------------------
                # [Phase 0 (누워있기) -> Phase 1 (준비 자세) 전환] : 약 1초 뒤
                mask_0_to_1 = (current_phase == 0) & (phase_timers > 60)
                if mask_0_to_1.any():
                    current_phase[mask_0_to_1] = 1
                    phase_timers[mask_0_to_1] = 0
                    print("➡️ [PHASE 1] Ready Policy 전환 완료")

                # [Phase 1 (준비 자세) -> Phase 2 (기립 스쿼트) 전환] : 약 0.5초 뒤
                mask_1_to_2 = (current_phase == 1) & (phase_timers > 30)
                if mask_1_to_2.any():
                    current_phase[mask_1_to_2] = 2
                    phase_timers[mask_1_to_2] = 0
                    print("➡️ [PHASE 2] Stand/Squat Policy 전환 완료 (실시간 균형 제어 가동)")

                # ----------------------------------------------------------------------
                # 🧠 [핵심] 현재 페이즈의 뇌(Policy)를 실행하여 실시간 타겟 액션 추출
                # ----------------------------------------------------------------------
                # 에셋 버퍼 구조에 맞춰 입력 관찰값(Obs) 텐서 정제
                if hasattr(unwrapped_env, "obs_buf") and unwrapped_env.obs_buf is not None:
                    obs = unwrapped_env.obs_buf
                else:
                    obs = torch.zeros((num_envs, policy_0.input_shape[0]), device=device) # 예외 방어용

                # 각 환경별로 활성화된 페이즈의 신경망을 통과시켜 '균형 잡힌 목표 각도' 계산
                for env_id in range(num_envs):
                    p = current_phase[env_id].item()
                    single_obs = obs[env_id].unsqueeze(0) # [1, Obs_Dim]
                    
                    if p == 0:
                        target_actions[env_id] = policy_0(single_obs).squeeze(0)[:num_dof]
                    elif p == 1:
                        target_actions[env_id] = policy_1(single_obs).squeeze(0)[:num_dof]
                    elif p == 2:
                        target_actions[env_id] = policy_2(single_obs).squeeze(0)[:num_dof]

                # ----------------------------------------------------------------------
                # 🦾 PhysX Tracing & Error Correction (틀어진 축 미세 조정)
                # ----------------------------------------------------------------------
                # 1. 실제 로봇의 관절 위치 읽기
                current_joint_pos = robot.data.joint_pos.clone()
                
                # 2. PPO가 계산한 이상적인 균형 각도(Target)와 실제 각도 사이의 오차 계산
                error = target_actions - current_joint_pos
                
                # 3. 오차가 한 번에 튀어 물리 버그가 나지 않도록 차단
                allowed_delta = torch.clamp(error, min=-MAX_DELTA, max=MAX_DELTA)
                
                # 4. 최종 출력 액션 결정
                actions = current_joint_pos + allowed_delta

                # ----------------------------------------------------------------------
                # 🚨 ActionManager 우회 및 순수 물리 타임스텝 전진
                # ----------------------------------------------------------------------
                if hasattr(unwrapped_env, "reset_buf"):
                    unwrapped_env.reset_buf[:] = False
                
                if hasattr(robot, "set_joint_position_target"):
                    robot.set_joint_position_target(actions)
                
                if hasattr(robot, "root_physx_view") and hasattr(robot.root_physx_view, "wake_up"):
                    robot.root_physx_view.wake_up()
                
                # 순수 물리 법칙 적용하여 1프레임 전진
                if hasattr(unwrapped_env, "sim") and hasattr(unwrapped_env.sim, "step"):
                    unwrapped_env.sim.step(render=True)
                else:
                    unwrapped_env._sim_step(render=True)

    except Exception as e:
        import traceback; traceback.print_exc()
    finally:
        env.close()
        simulation_app.close()

if __name__ == "__main__":
    main()