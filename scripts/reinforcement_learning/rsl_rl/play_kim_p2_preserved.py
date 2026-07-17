"""Play script with Phase 1 action injection.

Phase 1 구간은 standalone policy가 처리하고,
Phase 2 구간은 학습된 단일 policy가 처리.

Usage:
  python scripts/reinforcement_learning/rsl_rl/play_p2_preserved.py \
    --task G1-JointCommand-Phase2-v0 \
    --num_envs 1 \
    --checkpoint /path/to/phase2/model.pt \
    --phase1_checkpoint /path/to/phase1/model.pt \
    --phase1_switch_s 7.0 \
    --real-time
"""

import argparse
import sys

from isaaclab.app import AppLauncher

import cli_args  # isort: skip

parser = argparse.ArgumentParser(description="Play with Phase 1 injection.")
parser.add_argument("--num_envs", type=int, default=1)
parser.add_argument("--task", type=str, required=True)
parser.add_argument("--phase1_checkpoint", type=str, required=True,
                    help="Phase 1 standalone checkpoint path")
parser.add_argument("--phase1_switch_s", type=float, default=7.0,
                    help="Elapsed seconds marking end of Phase 1 (default: 7.0)")
parser.add_argument("--agent", type=str, default="rsl_rl_cfg_entry_point")
parser.add_argument("--real-time", action="store_true", default=False)
cli_args.add_rsl_rl_args(parser)
AppLauncher.add_app_launcher_args(parser)
args_cli, hydra_args = parser.parse_known_args()
sys.argv = [sys.argv[0]] + hydra_args

app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

import gymnasium as gym
import time
import torch

from rsl_rl.runners import OnPolicyRunner
from isaaclab.envs import DirectMARLEnv, ManagerBasedRLEnvCfg, DirectRLEnvCfg, DirectMARLEnvCfg, multi_agent_to_single_agent
from isaaclab.utils.assets import retrieve_file_path

from isaaclab_rl.rsl_rl import RslRlOnPolicyRunnerCfg, RslRlVecEnvWrapper

import isaaclab_tasks  # noqa: F401
from isaaclab_tasks.utils import get_checkpoint_path
from isaaclab_tasks.utils.hydra import hydra_task_config


@hydra_task_config(args_cli.task, args_cli.agent)
def main(env_cfg: ManagerBasedRLEnvCfg | DirectRLEnvCfg | DirectMARLEnvCfg, agent_cfg: RslRlOnPolicyRunnerCfg):
    agent_cfg = cli_args.update_rsl_rl_cfg(agent_cfg, args_cli)
    env_cfg.scene.num_envs = args_cli.num_envs
    env_cfg.seed = agent_cfg.seed
    env_cfg.sim.device = args_cli.device if args_cli.device is not None else env_cfg.sim.device

    env = gym.make(args_cli.task, cfg=env_cfg)
    if isinstance(env.unwrapped, DirectMARLEnv):
        env = multi_agent_to_single_agent(env)

    base_env = env.unwrapped
    env = RslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)

    # Phase 1 policy 로드 및 주입
    p1_path = retrieve_file_path(args_cli.phase1_checkpoint)
    p1_runner = OnPolicyRunner(env, agent_cfg.to_dict(), log_dir=None, device=agent_cfg.device)
    p1_runner.load(p1_path)
    p1_policy = p1_runner.get_inference_policy(device=base_env.device)
    base_env.set_phase1_policy(p1_policy, args_cli.phase1_switch_s)
    print(f"[INFO] Phase1 policy: {p1_path}")
    print(f"[INFO] Phase1 injection: t < {args_cli.phase1_switch_s:.1f}s")

    # 메인 policy 로드
    log_root_path = f"logs/rsl_rl/{agent_cfg.experiment_name}"
    if args_cli.checkpoint:
        resume_path = retrieve_file_path(args_cli.checkpoint)
    else:
        resume_path = get_checkpoint_path(log_root_path, agent_cfg.load_run, agent_cfg.load_checkpoint)

    runner = OnPolicyRunner(env, agent_cfg.to_dict(), log_dir=None, device=agent_cfg.device)
    runner.load(resume_path)
    policy = runner.get_inference_policy(device=base_env.device)
    print(f"[INFO] Main policy: {resume_path}")

    dt = env.unwrapped.step_dt
    obs, _ = env.get_observations()
    timestep = 0

    while simulation_app.is_running():
        start_time = time.time()
        with torch.inference_mode():
            actions = policy(obs)
            obs, _, _, _ = env.step(actions)

        timestep += 1
        sleep_time = dt - (time.time() - start_time)
        if args_cli.real_time and sleep_time > 0:
            time.sleep(sleep_time)

    env.close()


if __name__ == "__main__":
    main()
    simulation_app.close()
