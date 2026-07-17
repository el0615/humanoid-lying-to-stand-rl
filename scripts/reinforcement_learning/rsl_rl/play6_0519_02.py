import argparse
import sys
import torch
import gymnasium as gym
import numpy as np
import re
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
    joint_names = robot.joint_names
    num_dof = unwrapped_env.action_manager.total_action_dim 

    # --- [1. Gain 설정 강제 동기화] ---
    try:
        if hasattr(robot, "data") and hasattr(robot.data, "actuator_stiffness") and robot.data.actuator_stiffness is not None:
            robot.data.actuator_stiffness[:] = 150.0
            robot.data.actuator_damping[:] = 25.0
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
        print("✅ [PHYSICS] 관절 게인(P=150, D=25) 동기화 완료")
    except Exception as e:
        print(f"⚠️ 게인 우회 주입 중 예외 발생: {e}")

    # --- [2. 타겟 오프셋 Baseline 텐서 빌드] ---
    def create_target_tensors(target_dict):
        target_pose = torch.zeros(num_dof, device=device)
        for i, name in enumerate(joint_names):
            if i >= num_dof: break
            for key, val in target_dict.items():
                if key in name or re.match(key, name):
                    target_pose[i] = val
        return target_pose

    baseline_dict_p0 = {"left_hip_pitch_joint": -1.6426, "right_hip_pitch_joint": -1.6426, "torso_joint": -0.0016} 
    baseline_dict_p1 = {"left_hip_pitch_joint": -1.6461, "right_hip_pitch_joint": -1.6426, "torso_joint": -0.0016}
    baseline_dict_p2 = {
        "left_hip_pitch_joint": -0.4, "right_hip_pitch_joint": -0.4, 
        "torso_joint": -0.05, "knee": 0.7, "ankle_pitch": -0.3
    }

    baseline_p0 = create_target_tensors(baseline_dict_p0)
    baseline_p1 = create_target_tensors(baseline_dict_p1)
    baseline_p2 = create_target_tensors(baseline_dict_p2)

    # --- [3. 제어 상태 변수 초기화] ---
    env.reset()
    current_phase = torch.zeros(num_envs, dtype=torch.long, device=device) 
    dynamic_baseline = baseline_p0.clone().repeat(num_envs, 1)

    # 상태 전환 플래그
    trigger_p1 = torch.ones(num_envs, dtype=torch.bool, device=device)
    trigger_p2 = torch.ones(num_envs, dtype=torch.bool, device=device)

    print("🚨 [ENGINE OVERRIDE] PhysX 하드웨어 버퍼 다이렉트 드라이빙 가동")
    
    try:
        while simulation_app.is_running():
            with torch.inference_mode():
                # 내부 관찰값 버퍼 갱신
                if hasattr(unwrapped_env, "_refresh_buffered_data"):
                    unwrapped_env._refresh_buffered_data()

                # ----------------------------------------------------------------------
                # 🔄 즉시 페이즈 시퀀싱 및 정확한 Quat 텔레포트 (Step 제거 버전)
                # ----------------------------------------------------------------------
                # [Phase 0 -> Phase 1 전환]
                mask_0_to_1 = (current_phase == 0) & trigger_p1
                if mask_0_to_1.any():
                    current_phase[mask_0_to_1] = 1
                    dynamic_baseline[mask_0_to_1] = baseline_p1
                    trigger_p1[mask_0_to_1] = False

                # [Phase 1 -> Phase 2 전환] 로그 기반 정확한 쿼터니언 주입
                mask_1_to_2 = (current_phase == 1) & trigger_p2
                if mask_1_to_2.any():
                    current_phase[mask_1_to_2] = 2
                    dynamic_baseline[mask_1_to_2] = baseline_p2
                    trigger_p2[mask_1_to_2] = False
                    
                    # [물리 하드 덮어쓰기] 로그의 Pelvis Root Quat [W, X, Y, Z] 완벽 동기화
                    root_states = robot.data.root_state_w[mask_1_to_2].clone()
                    root_states[:, 2] = 0.78  # 공중 기립 안정화 높이
                    
                    # 🎯 요청하신 정확한 Quat 매핑 [W, X, Y, Z]
                    root_states[:, 3] = 0.3769   # Quat W
                    root_states[:, 4] = 0.3418   # Quat X
                    root_states[:, 5] = 0.5920   # Quat Y
                    root_states[:, 6] = 0.6250   # Quat Z
                    
                    root_states[:, 7:13] = 0.0   # 선속도 및 각속도 성분 완전 소멸
                    robot.write_root_state_to_sim(root_states, env_ids=mask_1_to_2)
                    
                    # 관절 상태도 초기화 (차렷 자세)
                    joint_pos_reset = robot.data.joint_pos[mask_1_to_2].clone()
                    joint_pos_reset[:] = 0.0
                    robot.write_joint_state_to_sim(joint_pos_reset, torch.zeros_like(joint_pos_reset), env_ids=mask_1_to_2)
                    
                    # 물리 메모리 즉시 압송
                    if hasattr(unwrapped_env, "scene") and hasattr(unwrapped_env.scene, "write_to_sim"):
                        unwrapped_env.scene.write_to_sim()

                # ----------------------------------------------------------------------
                # 🦾 하드웨어 다이렉트 모터 제어 액션 빌드
                # ----------------------------------------------------------------------
                actions = dynamic_baseline.clone()
                
                for idx, name in enumerate(joint_names):
                    if idx >= actions.shape[1]: break
                    
                    # Phase 0 & 1: 준비 단계 관절 서보 고정
                    if (current_phase == 0).any() or (current_phase == 1).any():
                        mask_p01 = (current_phase == 0) | (current_phase == 1)
                        if "hip_pitch" in name: actions[mask_p01, idx] = -1.4  
                        if "knee" in name: actions[mask_p01, idx] = 0.4
                            
                    # Phase 2: 실제 기립 지탱 강력 락다운
                    if (current_phase == 2).any():
                        mask_p2 = (current_phase == 2)
                        if "hip_pitch" in name: actions[mask_p2, idx] = 0.0   
                        if "knee" in name: actions[mask_p2, idx] = 0.6   
                        if "ankle" in name: actions[mask_p2, idx] = -0.15 

                # ----------------------------------------------------------------------
                # 🚨 ActionManager 우회 및 순수 물리 타임스텝 전진
                # ----------------------------------------------------------------------
                if hasattr(unwrapped_env, "reset_buf"):
                    unwrapped_env.reset_buf[:] = False
                
                if hasattr(robot, "set_joint_position_target"):
                    robot.set_joint_position_target(actions)
                
                if hasattr(robot, "root_physx_view") and hasattr(robot.root_physx_view, "wake_up"):
                    robot.root_physx_view.wake_up()
                
                # 순수 물리 엔진만 1프레임 전진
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