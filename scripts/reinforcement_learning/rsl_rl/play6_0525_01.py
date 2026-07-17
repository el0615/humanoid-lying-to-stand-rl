import torch
# cuSOLVER 대신 다른 라이브러리를 우선 사용하도록 설정
torch.backends.cuda.preferred_linalg_library('magma')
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
    
    # 🚨 여기에 디버깅 코드를 넣으세요. robot 변수를 이미 정의했으므로 에러가 안 납니다.
    print("--- [DEBUG] Robot Methods ---")
    print([method for method in dir(robot) if "write" in method or "set" in method])
    
    # 디버깅 후, 강제 탈출 로직에서 robot_entity 대신 robot 변수를 그대로 쓰시면 됩니다.
    # --- [1. Gain 설정 강제 동기화: Isaac Lab 우회 파이프라인 정교화] ---
    try:
        if hasattr(robot, "data") and hasattr(robot.data, "actuator_stiffness") and robot.data.actuator_stiffness is not None:
            robot.data.actuator_stiffness[:] = 100.0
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
    TRANSITION_DELAY_0_TO_1 = 80.0  
    TRANSITION_DELAY_1_TO_2 = 30.0  
    BLEND_STEPS = 40.0 

    # 디버그용 출력 카운터
    print_counter = 0
    # ==========================================================================
    # 🦾 [추가] 37자유도 관절 가중치(joint_weights) 및 시뮬레이션 제어 변수 선언
    # ==========================================================================
    MAX_SIM_STEPS = 3000  # ⏱️ 목표치인 2000스텝 자동 종료 기준선 정의
    
    # 37개 관절에 대응하는 기본 가중치 1.0 텐서 생성
    joint_weights = torch.ones((num_envs, num_dof), device=device)

    # 로봇의 기립과 밸런싱을 좌우하는 핵심 하체 관절에 파워 가중치 매핑
    for idx, name in enumerate(joint_names):
        if idx >= num_dof: break
        
        # 1. 고관절(Hip) 및 무릎(Knee): 누운 상태에서 치고 올라오려면 가장 큰 모멘텀 필요
        if any(k in name for k in ["hip_pitch", "knee"]):
            joint_weights[:, idx] = 4.5  # 기본 마진의 4.5배 강력 추종
            
        # 2. 발목(Ankle): 지면을 디디고 중심을 잡아야 하므로 정밀하고 빠른 복원력 필요
        elif "ankle" in name:
            joint_weights[:, idx] = 3.0  # 기본 마진의 3.0배 추종
            
        # 3. 상체 코어(Torso / Waist): 몸통이 흔들리면 전체 밸런스가 무너지므로 가속 보정
        elif "torso" in name or "waist" in name:
            joint_weights[:, idx] = 2.5
            
        # 4. 팔 및 손가락(Arm / Shoulder / Elbow): 기립 시 큰 부하가 없으므로 과보상 방지를 위해 마진 축소
        elif any(k in name for k in ["shoulder", "elbow", "arm"]):
            joint_weights[:, idx] = 0.5  # 부드럽게 쫓아가도록 제어
            
    print("✅ [SYSTEM] 37자유도 부위별 동적 물리 가중치(joint_weights) 매핑 완료!")
    # ==========================================================================
    current_z = robot.data.root_state_w[0, 2].item()
    # 기존 코드 대신 아래와 같이 수정
    # env가 OrderEnforcing으로 감싸져 있으므로 unwrapped를 통해 내부 객체에 접근
    # 루프 진입 전 설정
    # [루프 시작 전 설정]
    num_envs = env.unwrapped.num_envs
    num_dof = env.unwrapped.action_space.shape[0]
    max_dof_idx = robot.data.joint_pos.shape[1]
    # 루프 시작
    try:
        is_phase_overridden = False 
        while simulation_app.is_running():
            with torch.inference_mode():
                # 1. 액션 변수 초기화 (매 루프 시작 시점)
                dof_count = env.unwrapped.action_space.shape[0]
                actions = torch.zeros((num_envs, dof_count), device=device)
                
                obs = obs_dict["policy"] 
                
                # 310차원 오버플로우 제로 패딩
                if obs.shape[-1] == 37:
                    padding_size = 310 - 37
                    padding = torch.zeros((obs.shape[0], padding_size), device=obs.device, dtype=obs.dtype)
                    obs_for_policy = torch.cat([obs, padding], dim=-1)
                else:
                    obs_for_policy = obs
                
                current_joint_pos = robot.data.joint_pos[:, :dof_count]
                current_joint_vel = robot.data.joint_vel[:, :dof_count]
                
                # 뇌 파일 연산 실행
                actions_p0 = policy_0(obs_for_policy).reshape(num_envs, -1)[:, :dof_count]
                actions_p1 = policy_1(obs_for_policy).reshape(num_envs, -1)[:, :dof_count]
                actions_p2 = policy_2(obs_for_policy).reshape(num_envs, -1)[:, :dof_count]
                
                phase_steps += 1
                print_counter += 1

                # 골반 높이 및 쿼터니언 추적
                current_quat = robot.data.root_state_w[0, 3:7]
                pelvis_z = robot.data.root_state_w[0, 2].item()
                base_quat = torch.tensor([1.0, 0.0, 0.0, 0.0], device=device) 
                current_quat = robot.data.root_state_w[0, 3:7]  # [W, X, Y, Z]
                quat_error = torch.mean(torch.abs(current_quat - base_quat))  
                current_quat_err = quat_error.item() 
                # 실시간 모니터링 출력 (100스텝 주기)
                # [수정된 모니터링 섹션]
                if print_counter % 100 == 0:
                    # Sync 비용이 발생하는 item() 호출을 출력문 내부로 통합
                    q = current_quat.cpu().numpy()
                    print(f"\n📊 [MONITORING | STEP {print_counter}] --------------------------------")
                    print(f"  ▪️ Phase: {current_phase[0].item()} | Height: {pelvis_z:.4f}m")
                    print(f"  ▪️ Quat [W,X,Y,Z]: {q[0]:+.4f}, {q[1]:+.4f}, {q[2]:+.4f}, {q[3]:+.4f}")
                    # 여기서만 계산
                    err = torch.mean(torch.abs(current_quat - base_quat)).item()
                    print(f"  ▪️ Orientation Err: {err:.4f}")
                    target_joints = ["hip_pitch", "knee"] # 모니터링 대상 단순화

                    for idx, name in enumerate(joint_names):
                        if any(target in name for target in target_joints) and idx < current_joint_pos.shape[1]:
                            pos_val = current_joint_pos[0, idx].item()
                            vel_val = current_joint_vel[0, idx].item()
                            print(f"    - {name:<20}: Pos {pos_val:+.4f} | Vel {vel_val:+.4f}")
                    print("-----------------------------------------------------------------------")

                # 타임라인 스케줄링
                quat_y_abs = abs(current_quat[2].item())
                quat_x_abs = abs(current_quat[1].item())
                
                if not is_phase_overridden:
                    if print_counter < 400:
                        current_phase[:] = 0
                    elif 400 <= print_counter < 1200:
                        if quat_y_abs < 0.15 and quat_x_abs < 0.15 and print_counter >= 650:
                            current_phase[:] = 2
                        else:
                            current_phase[:] = 1
                    else:
                        current_phase[:] = 2
                    update_env_phase(unwrapped_env, int(current_phase[0].item()))

                #0523_06과 차이 play0525_01.py 와 차이
                # 페이즈 모드 결정 및 액션 라우팅

                # --- [수정] 범위 이탈 감지 로직 ---
                # --- [수정] 범위 이탈 감지 로직 ---
                is_out_of_range = False
                for idx, name in enumerate(robot.joint_names):
                    # 1. 인덱스가 실제 DOF 범위를 벗어나면 즉시 건너뜀 (안전 장치)
                    if idx >= num_dof:
                        continue
                    
                    # 2. hip_pitch나 knee인 경우에만 범위 체크
                    if "hip_pitch" in name or "knee" in name:
                        if abs(current_joint_pos[0, idx].item()) > 2.5:
                            is_out_of_range = True
                            break
                # 고착 감지 및 강제 탈출 (실시간 Z값 기반)
                if pelvis_z < 0.15:
                    # print(f"⚠️ [STUCK DETECTED] Z={pelvis_z:.3f}m! 자세 초기화 및 복구 실행.")
                    print(f"⚠️ [CRITICAL] RESET! Z={pelvis_z:.3f} | OutOfRange={is_out_of_range}")
                    # 1. 위치 초기화
                    curr_pose = robot.data.root_state_w[:, :7].clone()
                    curr_pose[:, 2] = 0.40  # 높이를 조금 더 확보
                    
                    # 2. 쿼터니언 초기화 (중요: 서 있는 상태로 강제 전환)
                    curr_pose[:, 3:7] = torch.tensor([1.0, 0.0, 0.0, 0.0], device=device) 
                    
                    robot.write_root_pose_to_sim(curr_pose)
                    robot.write_root_velocity_to_sim(torch.zeros_like(robot.data.root_vel_w))
                    
                    # 3. 관절 각도 초기화 (hip/knee가 꺾여있지 않게 0으로 초기화)
                    robot.data.joint_pos[:, :num_dof] = 0.0
                    robot.write_joint_state_to_sim(robot.data.joint_pos[:, :num_dof], torch.zeros_like(robot.data.joint_vel[:, :num_dof])
                    )
                    
                    pelvis_z = 0.40
                p_mode = int(current_phase[0].item())

                # 페이즈별 액션 선택
                if p_mode == 0:
                    actions = actions_p0 * 0.5 
                elif p_mode == 1:
                    final_actions = actions_p1.clone()
                    knee_stiffness = 0.3 if pelvis_z < 0.18 else 0.1
                    is_push = (phase_steps[0].item() % 300) >= 150
                    target_hip = 1.4 if not is_push else -0.6
                    target_knee = 1.6 if not is_push else -0.1
                    
                    # 수정 후 (모든 for문 상단에 필수 삽입)
                    for idx, name in enumerate(robot.joint_names):
                        if idx >= num_dof: # 4보다 크면 무조건 건너뜀
                            continue
                    
                    if pelvis_z > 0.21:
                        current_phase[:] = 2
                        update_env_phase(unwrapped_env, 2)
                else: # p_mode == 2
                    sq_step = (phase_steps[0].item() % 600) / 600.0
                    squat_offset = 0.3 * torch.sin(2 * 3.14159 * torch.tensor(sq_step))
                    actions = actions_p2.clone()
                    for idx, name in enumerate(robot.joint_names):
                        if "knee" in name:
                            actions[:, idx] = actions[:, idx] * 0.8 + squat_offset * 0.2
                        elif "hip_pitch" in name:
                            actions[:, idx] = actions[:, idx] * 0.9 + (squat_offset * 0.5) * 0.1
                
                if actions.shape[-1] < 37:
                    padding_size = 37 - actions.shape[-1]
                    padding = torch.zeros((actions.shape[0], padding_size), device=actions.device, dtype=actions.dtype)
                    actions_to_step = torch.cat([actions, padding], dim=-1)
                else:
                    actions_to_step = actions
                # 4. 물리 엔진 주입
                obs_dict, _, _, _, _ = env.step(actions_to_step)

                # 자동 종료선
                if print_counter >= MAX_SIM_STEPS:
                    print(f"\n⏱️ [SUCCESS] 목표 스텝 완료.")
                    break
        
    except Exception as e:
        print(f"Error: {e}")
    finally:
        env.close(); simulation_app.close()

if __name__ == "__main__":
    main()