"""Phase 4 training with Phase 1+2+3 action preservation.

Phase 1, 2, 3 checkpoint를 로드하여 action 주입.
Phase 4 구간에서만 policy 학습.

Usage:
  python train_p4_preserved.py \
    --task G1-JointCommand-Phase4-v0 \
    --phase1_checkpoint /path/to/phase1/model.pt \
    --phase2_checkpoint /path/to/phase2/model.pt \
    --phase3_checkpoint /path/to/phase3/model.pt \
    --phase1_switch_s 7.0 \
    --phase2_switch_s 13.0 \
    --phase3_switch_s 17.0
"""

import argparse
import sys

from isaaclab.app import AppLauncher

import cli_args  # isort: skip

parser = argparse.ArgumentParser(description="Phase 4 training with Phase 1+2+3 preserved.")
parser.add_argument("--video", action="store_true", default=False)
parser.add_argument("--video_length", type=int, default=200)
parser.add_argument("--video_interval", type=int, default=2000)
parser.add_argument("--num_envs", type=int, default=None)
parser.add_argument("--task", type=str, default=None)
parser.add_argument("--agent", type=str, default="rsl_rl_cfg_entry_point")
parser.add_argument("--seed", type=int, default=None)
parser.add_argument("--max_iterations", type=int, default=None)
parser.add_argument("--phase1_checkpoint", type=str, required=True,
                    help="Phase 1 checkpoint path")
parser.add_argument("--phase2_checkpoint", type=str, required=True,
                    help="Phase 2 checkpoint path")
parser.add_argument("--phase3_checkpoint", type=str, required=True,
                    help="Phase 3 checkpoint path")
parser.add_argument("--phase1_switch_s", type=float, default=7.0,
                    help="End of Phase 1 (warmup + phase1_duration, default 7.0)")
parser.add_argument("--phase2_switch_s", type=float, default=13.0,
                    help="End of Phase 2 (warmup + phase1 + phase2 duration, default 13.0)")
parser.add_argument("--phase3_switch_s", type=float, default=17.0,
                    help="End of Phase 3 (warmup + phase1 + phase2 + phase3 duration, default 17.0)")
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
from isaaclab.utils.io import dump_pickle, dump_yaml

from isaaclab_rl.rsl_rl import RslRlOnPolicyRunnerCfg, RslRlVecEnvWrapper

import isaaclab_tasks  # noqa: F401
from isaaclab_tasks.utils import get_checkpoint_path
from isaaclab_tasks.utils.hydra import hydra_task_config

torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True
torch.backends.cudnn.deterministic = False
torch.backends.cudnn.benchmark = False


class G1JointCommandPhase4Env(object):
    """Monkey-patching을 통한 Phase 1+2+3 policy action 주입 환경."""
    pass


class Phase123MaskedRunner(OnPolicyRunner):
    """Phase 1+2+3 스텝을 PPO 업데이트에서 제외하는 runner."""

    def __init__(self, env, train_cfg, log_dir, device, phase3_switch_s: float = 17.0, warmup_s: float = 2.0):
        super().__init__(env, train_cfg, log_dir, device)
        self._phase3_switch_s = phase3_switch_s
        self._phase123_mask_buf: list[torch.Tensor] = []
        self._phase4_idx: torch.Tensor | None = None
        base_env = env.unwrapped
        step_dt = base_env.step_dt
        runner = self

        # 워밍업 범위 안에서만 episode_length_buf 랜덤화
        warmup_steps = int(warmup_s / step_dt)
        base_env.episode_length_buf[:] = torch.randint_like(
            base_env.episode_length_buf, high=warmup_steps
        )
        print(f"[Phase123Masked] desync: episode_length_buf randomized in [0, {warmup_steps}) (warmup range)")

        # process_env_step 패치
        _orig_process = self.alg.process_env_step

        def _patched_process(rewards, dones, infos):
            elapsed = base_env.episode_length_buf.float() * step_dt
            not_phase4 = (elapsed <= runner._phase3_switch_s)
            phase4_mask = (~not_phase4).float().to(rewards.device).view(-1, *([1] * (rewards.dim() - 1)))
            rewards = rewards * phase4_mask
            runner._phase123_mask_buf.append(not_phase4.to(runner.device))
            return _orig_process(rewards, dones, infos)

        self.alg.process_env_step = _patched_process

        # compute_returns 패치
        _orig_compute = self.alg.compute_returns

        def _patched_compute(*args, **kwargs):
            result = _orig_compute(*args, **kwargs)
            if len(runner._phase123_mask_buf) == runner.num_steps_per_env:
                mask = torch.stack(runner._phase123_mask_buf, dim=0).unsqueeze(-1)
                runner.alg.storage.advantages[mask.expand_as(runner.alg.storage.advantages)] = 0.0
                is_phase4 = (~mask.squeeze(-1)).reshape(-1)
                runner._phase4_idx = is_phase4.nonzero().squeeze(-1)
                n_p4 = runner._phase4_idx.shape[0]
                n_total = is_phase4.shape[0]
                print(f"[Phase123Masked] Phase4 entries: {n_p4} / {n_total} ({100*n_p4//n_total}%)")
            runner._phase123_mask_buf.clear()
            return result

        self.alg.compute_returns = _patched_compute

        # alg.update 패치 (Phase 4 데이터만 학습)
        _orig_update = self.alg.update
        storage = self.alg.storage

        def _patched_update():
            if runner._phase4_idx is None or len(runner._phase4_idx) == 0:
                storage.clear()
                return {}

            p4 = runner._phase4_idx.to(runner.device)
            num_mini_batches = runner.alg.num_mini_batches
            num_epochs = runner.alg.num_learning_epochs

            obs_all   = storage.observations.flatten(0, 1)
            priv_all  = storage.privileged_observations.flatten(0, 1) if storage.privileged_observations is not None else obs_all
            act_all   = storage.actions.flatten(0, 1)
            val_all   = storage.values.flatten(0, 1)
            ret_all   = storage.returns.flatten(0, 1)
            log_all   = storage.actions_log_prob.flatten(0, 1)
            adv_all   = storage.advantages.flatten(0, 1)
            mu_all    = storage.mu.flatten(0, 1)
            sig_all   = storage.sigma.flatten(0, 1)

            obs_p4  = obs_all[p4];  priv_p4 = priv_all[p4]
            act_p4  = act_all[p4];  val_p4  = val_all[p4]
            ret_p4  = ret_all[p4];  log_p4  = log_all[p4]
            adv_p4  = adv_all[p4];  mu_p4   = mu_all[p4];  sig_p4 = sig_all[p4]

            p4_batch = len(p4)
            mb_size  = p4_batch // num_mini_batches

            def _phase4_gen(num_mb, num_ep):
                for _ in range(num_ep):
                    perm = torch.randperm(p4_batch, device=runner.device)
                    for i in range(num_mb):
                        idx = perm[i * mb_size: (i + 1) * mb_size]
                        yield (obs_p4[idx], priv_p4[idx], act_p4[idx],
                               val_p4[idx], adv_p4[idx], ret_p4[idx],
                               log_p4[idx], mu_p4[idx], sig_p4[idx],
                               (None, None), None, None)

            _orig_gen = storage.mini_batch_generator
            storage.mini_batch_generator = _phase4_gen
            result = _orig_update()
            storage.mini_batch_generator = _orig_gen
            runner._phase4_idx = None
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

    # Phase 1, 2, 3 policy 저장용 attribute 추가
    base_env._p1_policy = None
    base_env._p2_policy = None
    base_env._p3_policy = None
    base_env._p1_switch_s = 0.0
    base_env._p2_switch_s = 0.0
    base_env._p3_switch_s = 0.0
    base_env._cached_obs = None

    # 원본 step 메서드 저장
    _orig_step = base_env.step

    # step 메서드 override 함수
    def _phase_injected_step(action: torch.Tensor):
        """Phase 1+2+3 policy action 주입과 함께 step 실행."""
        elapsed = base_env.episode_length_buf.float() * base_env.step_dt

        if base_env._cached_obs is not None:
            # Phase 1 action 주입
            if base_env._p1_policy is not None:
                p1_mask = (elapsed >= 2.0) & (elapsed < base_env._p1_switch_s)
                if torch.any(p1_mask):
                    action = action.clone()
                    with torch.inference_mode():
                        action[p1_mask] = base_env._p1_policy(base_env._cached_obs)[p1_mask]

            # Phase 2 action 주입
            if base_env._p2_policy is not None:
                p2_mask = (elapsed >= base_env._p1_switch_s) & (elapsed < base_env._p2_switch_s)
                if torch.any(p2_mask):
                    action = action.clone()
                    with torch.inference_mode():
                        action[p2_mask] = base_env._p2_policy(base_env._cached_obs)[p2_mask]

            # Phase 3 action 주입
            if base_env._p3_policy is not None:
                p3_mask = (elapsed >= base_env._p2_switch_s) & (elapsed < base_env._p3_switch_s)
                if torch.any(p3_mask):
                    action = action.clone()
                    with torch.inference_mode():
                        action[p3_mask] = base_env._p3_policy(base_env._cached_obs)[p3_mask]

        # 원본 step 호출
        result = _orig_step(action)
        obs_dict = result[0]

        # Current obs 캐싱
        if isinstance(obs_dict, dict):
            base_env._cached_obs = obs_dict.get("policy", obs_dict)
        else:
            base_env._cached_obs = obs_dict

        return result

    # 원본 reset 메서드 저장
    _orig_reset = base_env.reset

    def _phase_injected_reset(seed=None, options=None):
        """Initial obs 캐싱과 함께 reset 실행."""
        obs, info = _orig_reset(seed=seed, options=options)
        if isinstance(obs, dict):
            base_env._cached_obs = obs.get("policy", obs)
        else:
            base_env._cached_obs = obs
        return obs, info

    # step, reset 메서드 교체
    base_env.step = _phase_injected_step
    base_env.reset = _phase_injected_reset

    # Phase 1 policy 로드 및 주입
    p1_path = retrieve_file_path(args_cli.phase1_checkpoint)
    p1_runner = OnPolicyRunner(env, agent_cfg.to_dict(), log_dir=None, device=agent_cfg.device)
    p1_runner.load(p1_path)
    p1_policy = p1_runner.get_inference_policy(device=base_env.device)
    base_env._p1_policy = p1_policy
    base_env._p1_switch_s = args_cli.phase1_switch_s
    print(f"[INFO] Phase1 policy loaded: {p1_path}")
    print(f"[INFO] Phase1 action injection: t < {args_cli.phase1_switch_s:.1f}s")

    # Phase 2 policy 로드 및 주입
    p2_path = retrieve_file_path(args_cli.phase2_checkpoint)
    p2_runner = OnPolicyRunner(env, agent_cfg.to_dict(), log_dir=None, device=agent_cfg.device)
    p2_runner.load(p2_path)
    p2_policy = p2_runner.get_inference_policy(device=base_env.device)
    base_env._p2_policy = p2_policy
    base_env._p2_switch_s = args_cli.phase2_switch_s
    print(f"[INFO] Phase2 policy loaded: {p2_path}")
    print(f"[INFO] Phase2 action injection: {args_cli.phase1_switch_s:.1f}s <= t < {args_cli.phase2_switch_s:.1f}s")

    # Phase 3 policy 로드 및 주입
    p3_path = retrieve_file_path(args_cli.phase3_checkpoint)
    p3_runner = OnPolicyRunner(env, agent_cfg.to_dict(), log_dir=None, device=agent_cfg.device)
    p3_runner.load(p3_path)
    p3_policy = p3_runner.get_inference_policy(device=base_env.device)
    base_env._p3_policy = p3_policy
    base_env._p3_switch_s = args_cli.phase3_switch_s
    print(f"[INFO] Phase3 policy loaded: {p3_path}")
    print(f"[INFO] Phase3 action injection: {args_cli.phase2_switch_s:.1f}s <= t < {args_cli.phase3_switch_s:.1f}s")

    # 메인 학습 runner
    resume_path = None
    if agent_cfg.resume:
        resume_path = get_checkpoint_path(log_root_path, agent_cfg.load_run, agent_cfg.load_checkpoint)

    os.makedirs(log_dir, exist_ok=True)
    dump_yaml(os.path.join(log_dir, "params", "env.yaml"), env_cfg)
    dump_yaml(os.path.join(log_dir, "params", "agent.yaml"), agent_cfg)
    dump_pickle(os.path.join(log_dir, "params", "env.pkl"), env_cfg)
    dump_pickle(os.path.join(log_dir, "params", "agent.pkl"), agent_cfg)

    runner = Phase123MaskedRunner(
        env, agent_cfg.to_dict(), log_dir=log_dir, device=agent_cfg.device,
        phase3_switch_s=args_cli.phase3_switch_s,
    )

    if resume_path:
        print(f"[INFO] Resuming from: {resume_path}")
        runner.load(resume_path)

    runner.learn(num_learning_iterations=agent_cfg.max_iterations, init_at_random_ep_len=False)
    env.close()


if __name__ == "__main__":
    main()
    simulation_app.close()
