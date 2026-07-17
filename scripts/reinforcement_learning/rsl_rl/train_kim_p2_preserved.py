"""Phase 2 curriculum training with Phase 1 action preservation.

Phase 1 구간에서는 학습 policy 대신 Phase 1 standalone policy action을 주입하여
catastrophic forgetting 없이 Phase 2만 학습.

Usage:
  python scripts/reinforcement_learning/rsl_rl/train_p2_preserved.py \
    --task G1-JointCommand-Phase2-v0 \
    --phase1_checkpoint /path/to/phase1/model.pt \
    --resume  # Phase 2 체크포인트에서 이어서 할 경우
"""

import argparse
import sys

from isaaclab.app import AppLauncher

import cli_args  # isort: skip

parser = argparse.ArgumentParser(description="Phase 2 training with Phase 1 preserved.")
parser.add_argument("--video", action="store_true", default=False)
parser.add_argument("--video_length", type=int, default=200)
parser.add_argument("--video_interval", type=int, default=2000)
parser.add_argument("--num_envs", type=int, default=None)
parser.add_argument("--task", type=str, default=None)
parser.add_argument("--agent", type=str, default="rsl_rl_cfg_entry_point")
parser.add_argument("--seed", type=int, default=None)
parser.add_argument("--max_iterations", type=int, default=None)
parser.add_argument("--phase1_checkpoint", type=str, required=True,
                    help="Phase 1 standalone checkpoint path for action injection")
parser.add_argument("--phase1_switch_s", type=float, default=7.0,
                    help="Elapsed seconds marking end of Phase 1 (warmup + phase1_duration, default 7.0)")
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
import torch
from datetime import datetime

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
from isaaclab.utils.io import dump_pickle, dump_yaml

from isaaclab_rl.rsl_rl import RslRlOnPolicyRunnerCfg, RslRlVecEnvWrapper

import isaaclab_tasks  # noqa: F401
from isaaclab_tasks.utils import get_checkpoint_path
from isaaclab_tasks.utils.hydra import hydra_task_config

torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True
torch.backends.cudnn.deterministic = False
torch.backends.cudnn.benchmark = False


class Phase1MaskedRunner(OnPolicyRunner):
    """Phase 1 스텝을 PPO 업데이트에서 제외하는 runner.

    Phase 1 구간의 advantage를 0으로 만들어 training policy gradient에
    Phase 1 injection된 action이 영향을 주지 않도록 한다.
    → noise_std 증가 방지, Phase 2만 순수하게 학습.
    """

    def __init__(self, env, train_cfg, log_dir, device, phase1_switch_s: float = 7.0, warmup_s: float = 2.0):
        super().__init__(env, train_cfg, log_dir, device)
        self._phase1_switch_s = phase1_switch_s
        self._phase1_mask_buf: list[torch.Tensor] = []
        self._phase2_idx: torch.Tensor | None = None
        base_env = env.unwrapped
        step_dt = base_env.step_dt
        runner = self

        # 워밍업 범위 안에서만 episode_length_buf 랜덤화 → desync, 물리 불일치 최소 (in-place)
        warmup_steps = int(warmup_s / step_dt)
        base_env.episode_length_buf[:] = torch.randint_like(
            base_env.episode_length_buf, high=warmup_steps
        )
        print(f"[Phase1Masked] desync: episode_length_buf randomized in [0, {warmup_steps}) (warmup range)")

        # process_env_step을 패치하여 각 스텝마다 non-Phase2 mask 수집
        _orig_process = self.alg.process_env_step
        _warmup_s = warmup_s

        def _patched_process(rewards, dones, infos):
            elapsed = base_env.episode_length_buf.float() * step_dt
            not_phase2 = (elapsed <= runner._phase1_switch_s)  # warmup + phase1 모두 포함
            # reward 0 → value function이 Phase 2만 학습
            phase2_mask = (~not_phase2).float().to(rewards.device).view(-1, *([1] * (rewards.dim() - 1)))
            rewards = rewards * phase2_mask
            # advantage 0 처리용 mask 수집 (warmup + phase1)
            runner._phase1_mask_buf.append(not_phase2.to(runner.device))
            return _orig_process(rewards, dones, infos)

        self.alg.process_env_step = _patched_process

        # compute_returns를 패치하여 Phase2 전용 mini_batch_generator 설치
        _orig_compute = self.alg.compute_returns

        def _patched_compute(*args, **kwargs):
            result = _orig_compute(*args, **kwargs)
            if len(runner._phase1_mask_buf) == runner.num_steps_per_env:
                mask = torch.stack(runner._phase1_mask_buf, dim=0).unsqueeze(-1)
                # advantage zeroing (value function 영향 최소화)
                runner.alg.storage.advantages[mask.expand_as(runner.alg.storage.advantages)] = 0.0
                # Phase 2 indices 저장 → mini_batch_generator 필터링용
                is_phase2 = (~mask.squeeze(-1)).reshape(-1)  # [num_steps * num_envs]
                runner._phase2_idx = is_phase2.nonzero().squeeze(-1)
                n_p2 = runner._phase2_idx.shape[0]
                n_total = is_phase2.shape[0]
                print(f"[Phase1Masked] Phase2 entries: {n_p2} / {n_total} ({100*n_p2//n_total}%)")
            runner._phase1_mask_buf.clear()
            return result

        self.alg.compute_returns = _patched_compute

        # alg.update를 패치하여 Phase2 데이터만 mini-batch에 포함
        _orig_update = self.alg.update
        storage = self.alg.storage

        def _patched_update():
            if runner._phase2_idx is None or len(runner._phase2_idx) == 0:
                storage.clear()  # update 스킵 시에도 버퍼 반드시 비워야 함
                return {}

            p2 = runner._phase2_idx.to(runner.device)
            num_mini_batches = runner.alg.num_mini_batches
            num_epochs = runner.alg.num_learning_epochs

            # Phase 2 전용 mini_batch_generator 임시 교체
            obs_all   = storage.observations.flatten(0, 1)
            priv_all  = storage.privileged_observations.flatten(0, 1) if storage.privileged_observations is not None else obs_all
            act_all   = storage.actions.flatten(0, 1)
            val_all   = storage.values.flatten(0, 1)
            ret_all   = storage.returns.flatten(0, 1)
            log_all   = storage.actions_log_prob.flatten(0, 1)
            adv_all   = storage.advantages.flatten(0, 1)
            mu_all    = storage.mu.flatten(0, 1)
            sig_all   = storage.sigma.flatten(0, 1)

            obs_p2  = obs_all[p2];  priv_p2 = priv_all[p2]
            act_p2  = act_all[p2];  val_p2  = val_all[p2]
            ret_p2  = ret_all[p2];  log_p2  = log_all[p2]
            adv_p2  = adv_all[p2];  mu_p2   = mu_all[p2];  sig_p2 = sig_all[p2]

            p2_batch = len(p2)
            mb_size  = p2_batch // num_mini_batches

            def _phase2_gen(num_mb, num_ep):
                for _ in range(num_ep):
                    perm = torch.randperm(p2_batch, device=runner.device)
                    for i in range(num_mb):
                        idx = perm[i * mb_size: (i + 1) * mb_size]
                        yield (obs_p2[idx], priv_p2[idx], act_p2[idx],
                               val_p2[idx], adv_p2[idx], ret_p2[idx],
                               log_p2[idx], mu_p2[idx], sig_p2[idx],
                               (None, None), None, None)

            _orig_gen = storage.mini_batch_generator
            storage.mini_batch_generator = _phase2_gen
            result = _orig_update()
            storage.mini_batch_generator = _orig_gen
            runner._phase2_idx = None
            return result

        self.alg.update = _patched_update


@hydra_task_config(args_cli.task, args_cli.agent)
def main(env_cfg: ManagerBasedRLEnvCfg | DirectRLEnvCfg | DirectMARLEnvCfg, agent_cfg: RslRlOnPolicyRunnerCfg):
    agent_cfg = cli_args.update_rsl_rl_cfg(agent_cfg, args_cli)
    env_cfg.scene.num_envs = args_cli.num_envs if args_cli.num_envs is not None else env_cfg.scene.num_envs
    agent_cfg.max_iterations = args_cli.max_iterations if args_cli.max_iterations is not None else agent_cfg.max_iterations
    env_cfg.seed = agent_cfg.seed
    env_cfg.sim.device = args_cli.device if args_cli.device is not None else env_cfg.sim.device

    log_root_path = os.path.abspath(os.path.join("logs", "rsl_rl", agent_cfg.experiment_name))
    log_dir = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    if agent_cfg.run_name:
        log_dir += f"_{agent_cfg.run_name}"
    log_dir = os.path.join(log_root_path, log_dir)

    env = gym.make(args_cli.task, cfg=env_cfg, render_mode="rgb_array" if args_cli.video else None)
    if isinstance(env.unwrapped, DirectMARLEnv):
        env = multi_agent_to_single_agent(env)

    if args_cli.video:
        video_kwargs = {
            "video_folder": os.path.join(log_dir, "videos", "train"),
            "step_trigger": lambda step: step % args_cli.video_interval == 0,
            "video_length": args_cli.video_length,
            "disable_logger": True,
        }
        env = gym.wrappers.RecordVideo(env, **video_kwargs)

    base_env = env.unwrapped
    env = RslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)

    # Phase 1 policy 로드 및 주입
    p1_path = retrieve_file_path(args_cli.phase1_checkpoint)
    p1_runner = OnPolicyRunner(env, agent_cfg.to_dict(), log_dir=None, device=agent_cfg.device)
    p1_runner.load(p1_path)
    p1_policy = p1_runner.get_inference_policy(device=base_env.device)
    base_env.set_phase1_policy(p1_policy, args_cli.phase1_switch_s)
    print(f"[INFO] Phase1 policy loaded: {p1_path}")
    print(f"[INFO] Phase1 action injection: t < {args_cli.phase1_switch_s:.1f}s")

    # 메인 학습 runner
    resume_path = None
    if agent_cfg.resume:
        resume_path = get_checkpoint_path(log_root_path, agent_cfg.load_run, agent_cfg.load_checkpoint)

    os.makedirs(log_dir, exist_ok=True)
    dump_yaml(os.path.join(log_dir, "params", "env.yaml"), env_cfg)
    dump_yaml(os.path.join(log_dir, "params", "agent.yaml"), agent_cfg)
    dump_pickle(os.path.join(log_dir, "params", "env.pkl"), env_cfg)
    dump_pickle(os.path.join(log_dir, "params", "agent.pkl"), agent_cfg)

    runner = Phase1MaskedRunner(
        env, agent_cfg.to_dict(), log_dir=log_dir, device=agent_cfg.device,
        phase1_switch_s=args_cli.phase1_switch_s,
    )

    if resume_path:
        print(f"[INFO] Resuming from: {resume_path}")
        runner.load(resume_path)

    runner.learn(num_learning_iterations=agent_cfg.max_iterations, init_at_random_ep_len=False)
    env.close()


if __name__ == "__main__":
    main()
    simulation_app.close()
