"""Unified play script for Phase 1, 2, 3, 4 policies.

Phase 1~4 checkpoint를 지정하고 순서대로 실행.

Usage:
  # Phase 1+2+3+4 (모두)
  python play_p4_preserved.py \
    --task G1-JointCommand-Phase4-Play-v0 \
    --phase1_checkpoint /path/to/phase1/model.pt \
    --phase2_checkpoint /path/to/phase2/model.pt \
    --phase3_checkpoint /path/to/phase3/model.pt \
    --phase4_checkpoint /path/to/phase4/model.pt

  # Phase 1+2+3만
  python play_p4_preserved.py \
    --task G1-JointCommand-Phase3-Play-v0 \
    --phase1_checkpoint /path/to/phase1/model.pt \
    --phase2_checkpoint /path/to/phase2/model.pt \
    --phase3_checkpoint /path/to/phase3/model.pt
"""

import argparse
import sys

from isaaclab.app import AppLauncher

import cli_args  # isort: skip

parser = argparse.ArgumentParser(description="Play unified phase policies (1~4).")
parser.add_argument("--video", action="store_true", default=False, help="Record videos.")
parser.add_argument("--video_length", type=int, default=200, help="Video length (steps).")
parser.add_argument("--num_envs", type=int, default=None, help="Number of environments.")
parser.add_argument("--task", type=str, default=None, help="Task name.")
parser.add_argument("--agent", type=str, default="rsl_rl_cfg_entry_point", help="Agent config.")
parser.add_argument("--seed", type=int, default=None, help="Seed.")
parser.add_argument("--print_height", action="store_true", default=False, help="Print height info.")
parser.add_argument("--real-time", action="store_true", default=False, help="Real-time mode.")
parser.add_argument("--phase1_checkpoint", type=str, default=None, help="Phase 1 checkpoint")
parser.add_argument("--phase2_checkpoint", type=str, default=None, help="Phase 2 checkpoint")
parser.add_argument("--phase3_checkpoint", type=str, default=None, help="Phase 3 checkpoint")
parser.add_argument("--phase4_checkpoint", type=str, default=None, help="Phase 4 checkpoint")
parser.add_argument("--phase1_switch_s", type=float, default=7.0, help="End of Phase 1")
parser.add_argument("--phase2_switch_s", type=float, default=13.0, help="End of Phase 2")
parser.add_argument("--phase3_switch_s", type=float, default=17.0, help="End of Phase 3")
cli_args.add_rsl_rl_args(parser)
AppLauncher.add_app_launcher_args(parser)
args_cli, hydra_args = parser.parse_known_args()

if args_cli.video:
    args_cli.enable_cameras = True
sys.argv = [sys.argv[0]] + hydra_args

app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

import gymnasium as gym
import os
import time
import torch

from rsl_rl.runners import OnPolicyRunner

from isaaclab.envs import (
    DirectMARLEnv,
    DirectMARLEnvCfg,
    DirectRLEnvCfg,
    ManagerBasedRLEnvCfg,
    multi_agent_to_single_agent,
)
from isaaclab.utils.assets import retrieve_file_path

from isaaclab_rl.rsl_rl import RslRlOnPolicyRunnerCfg, RslRlVecEnvWrapper

import isaaclab_tasks  # noqa: F401
from isaaclab_tasks.utils.hydra import hydra_task_config

torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True
torch.backends.cudnn.deterministic = False
torch.backends.cudnn.benchmark = False


@hydra_task_config(args_cli.task, args_cli.agent)
def main(env_cfg: ManagerBasedRLEnvCfg | DirectRLEnvCfg | DirectMARLEnvCfg, agent_cfg: RslRlOnPolicyRunnerCfg):
    """Play with unified phase policies."""
    agent_cfg = cli_args.update_rsl_rl_cfg(agent_cfg, args_cli)
    env_cfg.scene.num_envs = args_cli.num_envs if args_cli.num_envs is not None else env_cfg.scene.num_envs
    env_cfg.seed = agent_cfg.seed
    env_cfg.sim.device = args_cli.device if args_cli.device is not None else env_cfg.sim.device

    # 로드할 checkpoint 목록
    checkpoints = []
    checkpoint_names = []
    if args_cli.phase1_checkpoint:
        checkpoints.append(args_cli.phase1_checkpoint)
        checkpoint_names.append("Phase 1")
    if args_cli.phase2_checkpoint:
        checkpoints.append(args_cli.phase2_checkpoint)
        checkpoint_names.append("Phase 2")
    if args_cli.phase3_checkpoint:
        checkpoints.append(args_cli.phase3_checkpoint)
        checkpoint_names.append("Phase 3")
    if args_cli.phase4_checkpoint:
        checkpoints.append(args_cli.phase4_checkpoint)
        checkpoint_names.append("Phase 4")

    if not checkpoints:
        print("[ERROR] At least one checkpoint must be provided!")
        return

    log_dir = os.path.dirname(retrieve_file_path(checkpoints[0]))

    # 환경 생성
    env = gym.make(args_cli.task, cfg=env_cfg, render_mode="rgb_array" if args_cli.video else None)
    if isinstance(env.unwrapped, DirectMARLEnv):
        env = multi_agent_to_single_agent(env)

    if args_cli.video:
        video_kwargs = {
            "video_folder": os.path.join(log_dir, "videos", "play"),
            "step_trigger": lambda step: step == 0,
            "video_length": args_cli.video_length,
            "disable_logger": True,
        }
        env = gym.wrappers.RecordVideo(env, **video_kwargs)

    env = RslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)
    base_env = env.unwrapped

    # 모든 checkpoint 로드
    policies = []
    for i, ckpt_path in enumerate(checkpoints):
        full_path = retrieve_file_path(ckpt_path)
        print(f"[INFO] Loading {checkpoint_names[i]}: {full_path}")
        runner = OnPolicyRunner(env, agent_cfg.to_dict(), log_dir=None, device=agent_cfg.device)
        runner.load(full_path)
        policy = runner.get_inference_policy(device=base_env.device)
        policies.append(policy)

    # Policy 선택 함수
    def get_policy(elapsed):
        """시간에 따라 적절한 policy 반환."""
        if len(policies) == 1:
            return policies[0]
        elif len(policies) == 2:
            if elapsed < args_cli.phase1_switch_s:
                return policies[0]
            else:
                return policies[1]
        elif len(policies) == 3:
            if elapsed < args_cli.phase1_switch_s:
                return policies[0]
            elif elapsed < args_cli.phase2_switch_s:
                return policies[1]
            else:
                return policies[2]
        elif len(policies) == 4:
            if elapsed < args_cli.phase1_switch_s:
                return policies[0]
            elif elapsed < args_cli.phase2_switch_s:
                return policies[1]
            elif elapsed < args_cli.phase3_switch_s:
                return policies[2]
            else:
                return policies[3]
        return policies[-1]

    print(f"\n[INFO] Loaded {len(policies)} policies: {', '.join(checkpoint_names)}")
    if len(policies) >= 2:
        print(f"[INFO] Phase boundaries: Phase1 ends at {args_cli.phase1_switch_s:.1f}s")
    if len(policies) >= 3:
        print(f"[INFO]                   Phase2 ends at {args_cli.phase2_switch_s:.1f}s")
    if len(policies) >= 4:
        print(f"[INFO]                   Phase3 ends at {args_cli.phase3_switch_s:.1f}s\n")

    # Desync initialization (train과 동일)
    warmup_s = 2.0
    step_dt = base_env.step_dt
    warmup_steps = int(warmup_s / step_dt)
    base_env.episode_length_buf[:] = torch.randint_like(
        base_env.episode_length_buf, high=warmup_steps
    )
    print(f"[INFO] Warmup desync: episode_length_buf randomized in [0, {warmup_steps})")

    # print_height 설정
    if args_cli.print_height:
        from isaaclab_tasks.manager_based.locomotion.velocity.config.g1.joint_command_mdp import (
            COMMAND_JOINT_NAMES, COMMAND_JOINT_START,
        )
        _robot = base_env.scene["robot"]
        _torso_idx  = next((i for i, n in enumerate(_robot.data.body_names) if n == "torso_link"), None)
        _pelvis_idx = next((i for i, n in enumerate(_robot.data.body_names) if n == "pelvis"), None)
        _last_print_time = 0.0
        _cmd_joint_ids = None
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

    # reset
    obs, _ = env.get_observations()
    dt = base_env.step_dt

    # play loop
    while simulation_app.is_running():
        start_time = time.time()
        # Train과 동일한 방식: episode_length_buf 기반 elapsed 계산
        elapsed = base_env.episode_length_buf.float() * dt

        with torch.inference_mode():
            # 현재 phase에 맞는 policy 선택
            policy = get_policy(elapsed)
            # action 계산
            actions = policy(obs)
            # step
            obs, _, dones, infos = env.step(actions)

            # Episode 종료 감지 (자동 reset 후 desync 재초기화)
            if dones.any():
                base_env.episode_length_buf[:] = torch.randint_like(
                    base_env.episode_length_buf, high=warmup_steps
                )

        if args_cli.print_height and (time.time() - _last_print_time) >= 1.0:
            robot = base_env.scene["robot"]
            pelvis_z = robot.data.body_com_pos_w[0, _pelvis_idx, 2].item() if _pelvis_idx is not None else 0.0
            torso_z  = robot.data.body_com_pos_w[0, _torso_idx, 2].item() if _torso_idx is not None else 0.0
            upright  = -robot.data.projected_gravity_b[0, 2].item()
            # 현재 phase 표시
            if len(policies) == 1:
                phase_str = checkpoint_names[0]
            elif len(policies) == 2:
                phase_str = "Phase 1" if elapsed < args_cli.phase1_switch_s else "Phase 2"
            elif len(policies) == 3:
                if elapsed < args_cli.phase1_switch_s:
                    phase_str = "Phase 1"
                elif elapsed < args_cli.phase2_switch_s:
                    phase_str = "Phase 2"
                else:
                    phase_str = "Phase 3"
            else:
                if elapsed < args_cli.phase1_switch_s:
                    phase_str = "Phase 1"
                elif elapsed < args_cli.phase2_switch_s:
                    phase_str = "Phase 2"
                elif elapsed < args_cli.phase3_switch_s:
                    phase_str = "Phase 3"
                else:
                    phase_str = "Phase 4"
            elapsed_val = elapsed.item() if hasattr(elapsed, 'item') else float(elapsed)
            print(
                f"[t {elapsed_val:6.2f}s] [{phase_str:8s}] "
                f"pelvis: {pelvis_z:.3f}m  torso: {torso_z:.3f}m  upright: {upright:.2f}"
            )
            _last_print_time = time.time()

        # real-time mode
        if args_cli.real_time:
            elapsed_time = time.time() - start_time
            sleep_time = dt - elapsed_time
            if sleep_time > 0:
                time.sleep(sleep_time)

    env.close()


if __name__ == "__main__":
    main()
    simulation_app.close()
