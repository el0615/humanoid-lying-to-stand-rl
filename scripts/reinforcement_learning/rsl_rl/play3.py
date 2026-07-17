# Copyright (c) 2022-2025, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Script to play a checkpoint if an RL agent from RSL-RL."""

"""Launch Isaac Sim Simulator first."""

import argparse
import sys

from isaaclab.app import AppLauncher

# local imports
import cli_args  # isort: skip

# add argparse arguments
parser = argparse.ArgumentParser(description="Train an RL agent with RSL-RL.")
parser.add_argument("--video", action="store_true", default=False, help="Record videos during training.")
parser.add_argument("--video_length", type=int, default=200, help="Length of the recorded video (in steps).")
parser.add_argument(
    "--disable_fabric", action="store_true", default=False, help="Disable fabric and use USD I/O operations."
)
parser.add_argument("--num_envs", type=int, default=None, help="Number of environments to simulate.")
parser.add_argument("--task", type=str, default=None, help="Name of the task.")
parser.add_argument(
    "--agent", type=str, default="rsl_rl_cfg_entry_point", help="Name of the RL agent configuration entry point."
)
parser.add_argument("--seed", type=int, default=None, help="Seed used for the environment")
parser.add_argument("--print_height", action="store_true", default=False, help="Print pelvis/head height every 50 steps.")
parser.add_argument("--no_policy", action="store_true", default=False, help="Skip checkpoint loading and run with zero actions (pose inspection mode).")
parser.add_argument(
    "--use_pretrained_checkpoint",
    action="store_true",
    help="Use the pre-trained checkpoint from Nucleus.",
)
parser.add_argument("--real-time", action="store_true", default=False, help="Run in real-time, if possible.")
parser.add_argument(
    "--log_csv",
    type=str,
    default=None,
    help="If set, save robot joint data to CSV files per env (e.g. --log_csv play_log.csv → play_log_env0.csv, ...).",
)
# append RSL-RL cli arguments
cli_args.add_rsl_rl_args(parser)
# append AppLauncher cli args
AppLauncher.add_app_launcher_args(parser)
# parse the arguments
args_cli, hydra_args = parser.parse_known_args()
# always enable cameras to record video
if args_cli.video:
    args_cli.enable_cameras = True

# clear out sys.argv for Hydra
sys.argv = [sys.argv[0]] + hydra_args

# launch omniverse app
app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

"""Rest everything follows."""

import csv
import gymnasium as gym
import os
import time
import torch
from contextlib import ExitStack

from rsl_rl.runners import OnPolicyRunner

from isaaclab.envs import (
    DirectMARLEnv,
    DirectMARLEnvCfg,
    DirectRLEnvCfg,
    ManagerBasedRLEnvCfg,
    multi_agent_to_single_agent,
)
from isaaclab.utils.assets import retrieve_file_path
from isaaclab.utils.dict import print_dict
from isaaclab.utils.pretrained_checkpoint import get_published_pretrained_checkpoint

from isaaclab_rl.rsl_rl import RslRlOnPolicyRunnerCfg, RslRlVecEnvWrapper, export_policy_as_jit, export_policy_as_onnx

import isaaclab_tasks  # noqa: F401
from isaaclab_tasks.utils import get_checkpoint_path
from isaaclab_tasks.utils.hydra import hydra_task_config

# PLACEHOLDER: Extension template (do not remove this comment)


@hydra_task_config(args_cli.task, args_cli.agent)
def main(env_cfg: ManagerBasedRLEnvCfg | DirectRLEnvCfg | DirectMARLEnvCfg, agent_cfg: RslRlOnPolicyRunnerCfg):
    """Play with RSL-RL agent."""
    # grab task name for checkpoint path
    task_name = args_cli.task.split(":")[-1]
    train_task_name = task_name.replace("-Play", "")

    # override configurations with non-hydra CLI arguments
    agent_cfg = cli_args.update_rsl_rl_cfg(agent_cfg, args_cli)
    env_cfg.scene.num_envs = args_cli.num_envs if args_cli.num_envs is not None else env_cfg.scene.num_envs

    # set the environment seed
    env_cfg.seed = agent_cfg.seed
    env_cfg.sim.device = args_cli.device if args_cli.device is not None else env_cfg.sim.device

    # specify directory for logging experiments
    log_root_path = os.path.join("logs", "rsl_rl", agent_cfg.experiment_name)
    log_root_path = os.path.abspath(log_root_path)
    print(f"[INFO] Loading experiment from directory: {log_root_path}")

    # create isaac environment
    env = gym.make(args_cli.task, cfg=env_cfg, render_mode="rgb_array" if args_cli.video else None)

    # convert to single-agent instance if required by the RL algorithm
    if isinstance(env.unwrapped, DirectMARLEnv):
        env = multi_agent_to_single_agent(env)

    if args_cli.no_policy:
        print("[INFO] --no_policy: skipping checkpoint, running with zero actions.")
        log_dir = log_root_path
        env = RslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)
        num_actions = env.unwrapped.action_space.shape[-1]
        policy = lambda obs: torch.zeros(env.num_envs, num_actions, device=env.unwrapped.device)  # noqa: E731
        policy_nn = None
    else:
        if args_cli.use_pretrained_checkpoint:
            resume_path = get_published_pretrained_checkpoint("rsl_rl", train_task_name)
            if not resume_path:
                print("[INFO] Unfortunately a pre-trained checkpoint is currently unavailable for this task.")
                return
        elif args_cli.checkpoint:
            resume_path = retrieve_file_path(args_cli.checkpoint)
        else:
            resume_path = get_checkpoint_path(log_root_path, agent_cfg.load_run, agent_cfg.load_checkpoint)

        log_dir = os.path.dirname(resume_path)

        # wrap for video recording
        if args_cli.video:
            video_kwargs = {
                "video_folder": os.path.join(log_dir, "videos", "play"),
                "step_trigger": lambda step: step == 0,
                "video_length": args_cli.video_length,
                "disable_logger": True,
            }
            print("[INFO] Recording videos during training.")
            print_dict(video_kwargs, nesting=4)
            env = gym.wrappers.RecordVideo(env, **video_kwargs)

        # wrap around environment for rsl-rl
        env = RslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)

        print(f"[INFO]: Loading model checkpoint from: {resume_path}")
        ppo_runner = OnPolicyRunner(env, agent_cfg.to_dict(), log_dir=None, device=agent_cfg.device)
        ppo_runner.load(resume_path)

        # obtain the trained policy for inference
        policy = ppo_runner.get_inference_policy(device=env.unwrapped.device)

        # extract the neural network module
        try:
            policy_nn = ppo_runner.alg.policy
        except AttributeError:
            policy_nn = ppo_runner.alg.actor_critic

        # export policy to onnx/jit
        export_model_dir = os.path.join(os.path.dirname(resume_path), "exported")
        export_policy_as_jit(policy_nn, ppo_runner.obs_normalizer, path=export_model_dir, filename="policy.pt")
        export_policy_as_onnx(
            policy_nn, normalizer=ppo_runner.obs_normalizer, path=export_model_dir, filename="policy.onnx"
        )

    dt = env.unwrapped.step_dt
    base_env = env.unwrapped

    # CSV logging setup
    csv_files: list = []
    csv_writers: list = []

    with ExitStack() as csv_stack:
        if args_cli.log_csv:
            log_path = os.path.abspath(args_cli.log_csv)
            log_dir_csv = os.path.dirname(log_path) or "."
            log_base = os.path.splitext(os.path.basename(log_path))[0]
            os.makedirs(log_dir_csv, exist_ok=True)

            robot = base_env.scene["robot"]
            num_envs = base_env.num_envs
            num_joints = robot.data.joint_pos.shape[1]
            jnames = getattr(robot.data, "joint_names", None)

            def j_prefix(i: int) -> str:
                if jnames is not None and i < len(jnames):
                    return jnames[i]
                return f"j{i}"

            header = (
                ["step", "sim_time"]
                + [f"joint_pos_{j_prefix(i)}" for i in range(num_joints)]
                + [f"joint_vel_{j_prefix(i)}" for i in range(num_joints)]
                + ["root_lin_vel_x", "root_lin_vel_y", "root_lin_vel_z"]
                + ["root_ang_vel_x", "root_ang_vel_y", "root_ang_vel_z"]
                + ["vel_cmd_x", "vel_cmd_y", "ang_vel_cmd_z"]
            )

            for e in range(num_envs):
                fpath = os.path.join(log_dir_csv, f"{log_base}_env{e}.csv")
                f = csv_stack.enter_context(open(fpath, "w", newline=""))
                w = csv.writer(f)
                w.writerow(header)
                csv_files.append(f)
                csv_writers.append(w)

            print(
                f"[INFO] Logging play data to {num_envs} CSV files: "
                f"{log_dir_csv}/{log_base}_env0.csv ... {log_base}_env{num_envs - 1}.csv"
            )

        # reset environment
        obs, _ = env.get_observations()
        timestep = 0
        log_step = 0

        # head_link / torso_link 인덱스 캐싱
        _robot = base_env.scene["robot"]
        _head_idx  = next((i for i, n in enumerate(_robot.data.body_names) if n == "head_link"),  None)
        _torso_idx = next((i for i, n in enumerate(_robot.data.body_names) if n == "torso_link"), None)
        _last_print_time = 0.0

        # 부위별 목표 자세 정의
        _STAND_TARGET = {
            "left_hip_pitch_joint": -0.10, "right_hip_pitch_joint": -0.10,
            "left_hip_roll_joint":   0.00, "right_hip_roll_joint":   0.00,
            "left_hip_yaw_joint":    0.00, "right_hip_yaw_joint":    0.00,
            "left_knee_joint":       0.30, "right_knee_joint":       0.30,
            "left_ankle_roll_joint": 0.00, "right_ankle_roll_joint": 0.00,
            "torso_joint":           0.00,
            "left_shoulder_pitch_joint":  0.15, "right_shoulder_pitch_joint":  0.15,
            "left_shoulder_roll_joint":   0.25, "right_shoulder_roll_joint":  -0.25,
            "left_shoulder_yaw_joint":    0.00, "right_shoulder_yaw_joint":    0.00,
            "left_elbow_pitch_joint":     0.97, "right_elbow_pitch_joint":     0.97,
            "left_elbow_roll_joint":      0.00, "right_elbow_roll_joint":      0.00,
        }
        _LEG_JOINTS  = {k for k in _STAND_TARGET if any(x in k for x in ["hip", "knee", "ankle"])}
        _ARM_JOINTS  = {k for k in _STAND_TARGET if any(x in k for x in ["shoulder", "elbow", "wrist"])}
        _TORSO_JOINTS = {"torso_joint"}

        def _part_rmse(jnames, jpos, group):
            items = [
                (n, jpos[i].item() - _STAND_TARGET[n])
                for i, n in enumerate(jnames) if n in group
            ]
            if not items:
                return 0.0, "-", 0.0
            rmse = (sum(e**2 for _, e in items) / len(items)) ** 0.5
            worst_name, worst_err = max(items, key=lambda x: abs(x[1]))
            short = worst_name.replace("_joint", "").replace("left_", "L_").replace("right_", "R_")
            return rmse, short, worst_err

        # simulate environment
        while simulation_app.is_running():
            start_time = time.time()

            with torch.inference_mode():
                actions = policy(obs)
                obs, _, dones, _ = env.step(actions)
                if policy_nn is not None:
                    policy_nn.reset(dones)

            # ----------------------------------------------------
            # 🚨 [상태 추출 완료] 완벽한 자세와 숨겨진 물리량 데이터 🚨
            # 👇 0스텝(초기 소환 직후 텐션)과 300스텝(안정화된 후 텐션)을 모두 확인 👇
            if log_step in [0, 300]: 
                if log_step == 0:
                    print("\n" + "🚀" * 25)
                    print("🚀 [STEP 0] 로봇 소환 직후 초기 상태 및 텐션 🚀")
                else:
                    print("\n" + "🔥" * 25)
                    print("🔥 [STEP 300] 로봇 자세 안정화(Steady-State) 상태 🔥")
                print("-" * 50)
                
                current_robot = base_env.scene["robot"]
                
                # 1. 몸통 위치 & 회전
                local_pos = current_robot.data.root_pos_w[0] - base_env.scene.env_origins[0]
                root_rot = current_robot.data.root_quat_w[0]
                
                # 2. 몸통 속도 (선속도 & 각속도)
                root_lin_vel = current_robot.data.root_lin_vel_b[0]
                root_ang_vel = current_robot.data.root_ang_vel_b[0]
                
                print("=== [1] Root State (몸통 상태) ===")
                print(f"self.scene.robot.init_state.pos = ({local_pos[0]:.4f}, {local_pos[1]:.4f}, {local_pos[2]:.4f})")
                print(f"self.scene.robot.init_state.rot = ({root_rot[0]:.4f}, {root_rot[1]:.4f}, {root_rot[2]:.4f}, {root_rot[3]:.4f})")
                print(f"self.scene.robot.init_state.lin_vel = ({root_lin_vel[0]:.4f}, {root_lin_vel[1]:.4f}, {root_lin_vel[2]:.4f})")
                print(f"self.scene.robot.init_state.ang_vel = ({root_ang_vel[0]:.4f}, {root_ang_vel[1]:.4f}, {root_ang_vel[2]:.4f})\n")

                # 3. 관절 상태 (각도, 속도, AI의 Action, 토크)
                current_joint_names = current_robot.data.joint_names
                current_joint_pos = current_robot.data.joint_pos[0]
                current_joint_vel = current_robot.data.joint_vel[0]
                current_action = actions[0] # 인공지능이 현재 내리고 있는 모터 명령값
                current_torque = current_robot.data.applied_torque[0] # 현재 모터에 걸리고 있는 실제 물리적 토크
                
                print("=== [2] Joint Positions (관절 각도) ===")
                print("self.scene.robot.init_state.joint_pos = {")
                for name, pos in zip(current_joint_names, current_joint_pos):
                    print(f'    "{name}": {pos.item():.4f},')
                print("}\n")
                
                print("=== [3] Hidden Physics (관절 속도 및 AI 명령) ===")
                print("joint_vel (현재 관절이 움직이는 속도) = {")
                for name, vel in zip(current_joint_names, current_joint_vel):
                    if abs(vel.item()) > 0.05:
                        print(f'    "{name}": {vel.item():.4f},')
                print("}\n")

                print("actions (인공지능이 현재 버티기 위해 쓰는 힘/목표값) = {")
                for name, act in zip(current_joint_names, current_action):
                    if abs(act.item()) > 0.1:
                        print(f'    "{name}": {act.item():.4f},')
                print("}\n")

                print("=== [4] Applied Torque (현재 관절에 걸리는 실제 토크) ===")
                print("applied_torque (중력이 반영된 상태에서 모터가 내고 있는 물리적인 힘) = {")
                for name, torque in zip(current_joint_names, current_torque):
                    if abs(torque.item()) > 0.1:
                        print(f'    "{name}": {torque.item():.4f},')
                print("}\n")

                # 4. 강성 및 댐핑
                print("=== [5] Control Parameters (Stiffness & Damping) ===")
                print("[1. 설정 파일(Config)에 정의된 기본 PD 게인]")
                if hasattr(current_robot, 'cfg') and hasattr(current_robot.cfg, 'actuators'):
                    for act_name, act_cfg in current_robot.cfg.actuators.items():
                        stiffness = getattr(act_cfg, 'stiffness', 'N/A')
                        damping = getattr(act_cfg, 'damping', 'N/A')
                        print(f"  ▶ Actuator 그룹 '{act_name}': 강성(Kp) = {stiffness}, 댐핑(Kd) = {damping}")
                else:
                    print("  - (Actuator 설정을 찾을 수 없습니다.)")

                print("\n[2. 현재 물리엔진에 작용 중인 실제 값]")
                try:
                    if hasattr(current_robot.data, 'actuator_stiffness') and hasattr(current_robot.data, 'actuator_damping'):
                        stiff_val = current_robot.data.actuator_stiffness[0]
                        damp_val = current_robot.data.actuator_damping[0]
                        
                        print("joint_stiffness_and_damping = {")
                        for name, s, d in zip(current_joint_names, stiff_val, damp_val):
                            if s.item() > 0 or d.item() > 0:
                                print(f'    "{name}": Kp={s.item():.1f}, Kd={d.item():.1f},')
                        print("}")
                    else:
                        print("  - (현재 Isaac Lab 버전에서는 로봇 Data 객체에 실시간 stiffness/damping 텐서가 노출되어 있지 않거나 다른 변수명을 사용합니다.)")
                except Exception as e:
                    print(f"  - 텐서값 추출 실패: {e}")
                
                if log_step == 0:
                    print("🚀" * 25 + "\n")
                else:
                    print("🔥" * 25 + "\n")
            # ----------------------------------------------------

            # 정량 지표 출력 (--print_height 플래그 시 2초마다)
            if args_cli.print_height and (time.time() - _last_print_time) >= 2.0:
                robot = base_env.scene["robot"]
                pelvis_z = robot.data.root_pos_w[0, 2].item()
                head_z   = robot.data.body_com_pos_w[0, _head_idx, 2].item() if _head_idx is not None else 0.0
                upright  = -robot.data.projected_gravity_b[0, 2].item()  # 1.0 = 완전 직립

                jnames = robot.data.joint_names
                jpos   = robot.data.joint_pos[0]  # env 0 기준
                leg_rmse,   leg_w,   leg_we   = _part_rmse(jnames, jpos, _LEG_JOINTS)
                arm_rmse,   arm_w,   arm_we   = _part_rmse(jnames, jpos, _ARM_JOINTS)
                torso_rmse, torso_w, torso_we = _part_rmse(jnames, jpos, _TORSO_JOINTS)

                # torso_link roll / pitch / yaw 계산
                import math as _math
                if _torso_idx is not None:
                    tq = robot.data.body_quat_w[0, _torso_idx]  # (w, x, y, z)
                    w, x, y, z = tq[0].item(), tq[1].item(), tq[2].item(), tq[3].item()
                    t_roll  = _math.degrees(_math.atan2(2*(w*x + y*z), 1 - 2*(x*x + y*y)))
                    t_pitch = _math.degrees(_math.asin(max(-1.0, min(1.0, 2*(w*y - z*x)))))
                    t_yaw   = _math.degrees(_math.atan2(2*(w*z + x*y), 1 - 2*(y*y + z*z)))
                    torso_tilt_str = f"roll={t_roll:+.1f}°  pitch={t_pitch:+.1f}°  yaw={t_yaw:+.1f}°"
                else:
                    torso_tilt_str = "torso_link not found"

                print(
                    f"[step {log_step:5d}] "
                    f"pelvis: {pelvis_z:.3f}m  head: {head_z:.3f}m  upright: {upright:.2f}\n"
                    f"  leg  : rmse={leg_rmse:.3f}rad  worst={leg_w}({leg_we:+.3f}rad)\n"
                    f"  arm  : rmse={arm_rmse:.3f}rad  worst={arm_w}({arm_we:+.3f}rad)\n"
                    f"  torso: rmse={torso_rmse:.3f}rad  worst={torso_w}({torso_we:+.3f}rad)\n"
                    f"  torso tilt: {torso_tilt_str}"
                )
                _last_print_time = time.time()

            if args_cli.video:
                timestep += 1
                if timestep == args_cli.video_length:
                    break

            # CSV logging
            if csv_writers:
                robot = base_env.scene["robot"]
                sim_time = log_step * dt

                jpos_np  = robot.data.joint_pos.detach().cpu().numpy()
                jvel_np  = robot.data.joint_vel.detach().cpu().numpy()
                root_lin = robot.data.root_lin_vel_b.detach().cpu().numpy()
                root_ang = robot.data.root_ang_vel_b.detach().cpu().numpy()

                try:
                    vel_cmd = base_env.command_manager.get_command("base_velocity").detach().cpu().numpy()
                except Exception:
                    vel_cmd = [[0.0, 0.0, 0.0]] * base_env.num_envs

                for e in range(base_env.num_envs):
                    row = (
                        [log_step, f"{sim_time:.4f}"]
                        + jpos_np[e].tolist()
                        + jvel_np[e].tolist()
                        + root_lin[e].tolist()
                        + root_ang[e].tolist()
                        + list(vel_cmd[e])
                    )
                    csv_writers[e].writerow(row)

                for f in csv_files:
                    f.flush()
                log_step += 1

            if not csv_writers:
                log_step += 1

            # time delay for real-time evaluation
            sleep_time = dt - (time.time() - start_time)
            if args_cli.real_time and sleep_time > 0:
                time.sleep(sleep_time)

        if csv_files:
            print(
                f"[INFO] CSV saved (steps={log_step}): "
                f"{log_dir_csv}/{log_base}_env0.csv ... env{len(csv_files) - 1}.csv"
            )

    env.close()


if __name__ == "__main__":
    main()
    simulation_app.close()