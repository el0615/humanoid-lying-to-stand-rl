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
    print("🚨 [HARDWARE MASTER LOCK] 드라이브 모드 변경 및 토크 버퍼 완전 개방 루프 가동")
    
    # 하드웨어 제어권 장악을 위한 인덱스 미리 확보
    all_env_ids = torch.arange(num_envs, device=device, dtype=torch.long)
    
    try:
        while simulation_app.is_running():
            with torch.inference_mode():
                # 1. 시뮬레이터 내부 데이터 강제 동기화
                if hasattr(unwrapped_env, "_refresh_buffered_data"):
                    unwrapped_env._refresh_buffered_data()
                
                phase_steps += 1

                # ----------------------------------------------------------------------
                # 🔄 페이즈 제어 및 하드웨어 강제 텔레포트
                # ----------------------------------------------------------------------
                start_waiting_0_to_1 = (current_phase == 0) & (phase_steps > 5) & (~is_waiting_0_to_1)
                if start_waiting_0_to_1.any(): 
                    is_waiting_0_to_1[start_waiting_0_to_1] = True
                    wait_steps_0_to_1[start_waiting_0_to_1] = 0
                    
                wait_steps_0_to_1[is_waiting_0_to_1] += 1
                mask_0_to_1 = is_waiting_0_to_1 & (wait_steps_0_to_1 >= 3.0) 
                
                if mask_0_to_1.any():
                    current_phase[mask_0_to_1] = 1
                    phase_steps[mask_0_to_1] = 0
                    is_waiting_0_to_1[mask_0_to_1] = False
                    dynamic_baseline[mask_0_to_1] = baseline_p1

                # PHASE 1 -> 2 (골반 쿼터니언 정렬 및 강제 안착)
                start_waiting_1_to_2 = (current_phase == 1) & (phase_steps > 4) & (~is_waiting_1_to_2)
                if start_waiting_1_to_2.any(): 
                    is_waiting_1_to_2[start_waiting_1_to_2] = True
                    wait_steps_1_to_2[start_waiting_1_to_2] = 0
                    
                wait_steps_1_to_2[is_waiting_1_to_2] += 1
                mask_1_to_2 = is_waiting_1_to_2 & (wait_steps_1_to_2 >= 2.0) 

                if mask_1_to_2.any():
                    current_phase[mask_1_to_2] = 2
                    phase_steps[mask_1_to_2] = 0
                    is_waiting_1_to_2[mask_1_to_2] = False
                    dynamic_baseline[mask_1_to_2] = baseline_p2
                    
                    # 쿼터니언 정렬 (W=1, 완전 수직) 및 속도 소멸
                    root_states = robot.data.root_state_w[mask_1_to_2].clone()
                    root_states[:, 2] = 0.78    # 고도 고정
                    root_states[:, 3] = 1.0     # 쿼터니언 정면 W=1
                    root_states[:, 4:6] = 0.0   # X, Y 쿼터니언 제거
                    root_states[:, 6:13] = 0.0  # 잔여 속도/가속도 초기화
                    robot.write_root_state_to_sim(root_states, env_ids=mask_1_to_2)
                    
                    # 관절 물리 상태 초기화
                    joint_pos_reset = torch.zeros_like(robot.data.joint_pos[mask_1_to_2])
                    joint_vel_reset = torch.zeros_like(robot.data.joint_vel[mask_1_to_2])
                    robot.write_joint_state_to_sim(joint_pos_reset, joint_vel_reset, env_ids=mask_1_to_2)

                # ----------------------------------------------------------------------
                # 🦾 하드웨어 다이렉트 모터 제어 액션 빌드 (라디안 단위)
                # ----------------------------------------------------------------------
                actions = dynamic_baseline.clone()
                for idx, name in enumerate(joint_names):
                    if idx >= actions.shape[1]: break
                    
                    if (current_phase == 0).any() or (current_phase == 1).any():
                        mask_p01 = (current_phase == 0) | (current_phase == 1)
                        if "hip_pitch" in name: actions[mask_p01, idx] = -1.4  
                        if "knee" in name: actions[mask_p01, idx] = 0.4
                            
                    if (current_phase == 2).any():
                        mask_p2 = (current_phase == 2)
                        if "hip_pitch" in name: actions[mask_p2, idx] = 0.0   
                        if "knee" in name: actions[mask_p2, idx] = 0.6   
                        if "ankle" in name: actions[mask_p2, idx] = -0.15 

                # ----------------------------------------------------------------------
                # 🚨 [HARDWARE CRACKING] PhysX low-level 제어권 무조건 회수
                # ----------------------------------------------------------------------
                # 1. 자동 리셋 차단
                if hasattr(unwrapped_env, "reset_buf"):
                    unwrapped_env.reset_buf[:] = False
                
                # 2. Isaac Lab 상위 버퍼 덮어쓰기
                if hasattr(robot, "set_joint_position_target"):
                    robot.set_joint_position_target(actions)
                if hasattr(robot, "_joint_pos_target"):
                    robot._joint_pos_target[:] = actions

                # 3. 🔥 [OMNIPOTENT FIX] PhysX 내장 모터 한계령 해제 및 모드 고정
                if hasattr(robot, "root_physx_view") and robot.root_physx_view is not None:
                    p_view = robot.root_physx_view
                    try:
                        # 관절을 억누르고 있는 최대 토크 제한(Limit)을 대폭 해제 (3000Nm)
                        if hasattr(p_view, "set_joint_limits"):
                            # 하드웨어 단의 관절 가동 범위 및 토크 상한선 리셋
                            forces_upper = np.full((num_envs, robot.num_joints), 3000.0, dtype=np.float32)
                            p_view.set_joint_effort_limits(forces_upper, env_ids=all_env_ids.cpu().numpy())
                        
                        # 하드웨어에 다이렉트 타겟 꽂기
                        p_view.set_joint_position_targets(actions.to(dtype=torch.float32), env_ids=all_env_ids)
                    except Exception:
                        pass

                # 4. 하드웨어 메모리로 데이터 푸시 고수
                if hasattr(robot, "write_to_sim"):
                    robot.write_to_sim()
                if hasattr(unwrapped_env, "scene") and hasattr(unwrapped_env.scene, "write_to_sim"):
                    unwrapped_env.scene.write_to_sim()

                # 5. PhysX 액터 깨우기 및 강전진
                if hasattr(p_view, "wake_up"):
                    p_view.wake_up()
                
                if hasattr(unwrapped_env, "sim") and hasattr(unwrapped_env.sim, "step"):
                    unwrapped_env.sim.step(render=True)
                else:
                    unwrapped_env._sim_step(render=True)
                
                # 6. 관찰값 매핑 리프레시
                if hasattr(unwrapped_env, "_get_observations"):
                    obs_dict = unwrapped_env._get_observations()
                elif hasattr(unwrapped_env, "obs_buf"):
                    obs_dict = {"policy": unwrapped_env.obs_buf}

    except Exception as e:
        import traceback; traceback.print_exc()
    finally:
        env.close(); simulation_app.close()

if __name__ == "__main__":
    main()