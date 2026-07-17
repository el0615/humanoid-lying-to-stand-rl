"""Unified curriculum training script for G1 get-up phases.

체크포인트 수에 따라 자동으로 학습할 Phase 결정:
  - checkpoint 없음     → Phase 1 학습
  - phase1만            → Phase 2 학습 (Phase 1 inject)
  - phase1 + phase2     → Phase 3 학습 (Phase 1+2 inject)
  - phase1+2+3          → Phase 4 학습 (Phase 1+2+3 inject)

Usage:
  # Phase 1
  python train_curriculum.py --task G1-JointCommand-Phase1-v0 --headless

  # Phase 2
  python train_curriculum.py --task G1-JointCommand-Phase2-v0 \
    --phase1_checkpoint logs/.../model.pt --headless

  # Phase 3
  python train_curriculum.py --task G1-JointCommand-Phase3-v0 \
    --phase1_checkpoint logs/.../model.pt \
    --phase2_checkpoint logs/.../model.pt --headless

  # Phase 4
  python train_curriculum.py --task G1-JointCommand-Phase4-v0 \
    --phase1_checkpoint logs/.../model.pt \
    --phase2_checkpoint logs/.../model.pt \
    --phase3_checkpoint logs/.../model.pt --headless
"""

import argparse
import sys

from isaaclab.app import AppLauncher

import cli_args  # isort: skip

parser = argparse.ArgumentParser(description="Unified curriculum training for G1 get-up.")
parser.add_argument("--video", action="store_true", default=False)
parser.add_argument("--video_length", type=int, default=200)
parser.add_argument("--video_interval", type=int, default=2000)
parser.add_argument("--num_envs", type=int, default=None)
parser.add_argument("--task", type=str, required=True, help="Task name (e.g. G1-JointCommand-Phase4-v0)")
parser.add_argument("--agent", type=str, default="rsl_rl_cfg_entry_point")
parser.add_argument("--seed", type=int, default=None)
parser.add_argument("--max_iterations", type=int, default=None)

# Phase checkpoints (선택적)
parser.add_argument("--phase1_checkpoint", type=str, default=None)
parser.add_argument("--phase2_checkpoint", type=str, default=None)
parser.add_argument("--phase3_checkpoint", type=str, default=None)

# Phase switch times
parser.add_argument("--phase1_switch_s", type=float, default=7.0,
                    help="End of Phase 1 (default: warmup 2s + phase1 5s = 7.0)")
parser.add_argument("--phase2_switch_s", type=float, default=13.0,
                    help="End of Phase 2 (default: 7.0 + phase2 6s = 13.0)")
parser.add_argument("--phase3_switch_s", type=float, default=17.0,
                    help="End of Phase 3 (default: 13.0 + phase3 5s + phase4_warmup 1s = 19.0)")

# Phase 4 전용
parser.add_argument("--phase4_warmup_s", type=float, default=2.0,
                    help="Phase 3 policy 연장 시간 (Phase 4 안정화용, default 1.0)")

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


class PhaseMaskedRunner(OnPolicyRunner):
    """이전 Phase 스텝을 PPO 업데이트에서 제외하는 통합 runner.

    current_phase_switch_s 이전 구간의 reward/advantage를 0으로 마스킹.
    현재 Phase 데이터만으로 PPO 업데이트.
    """

    def __init__(self, env, train_cfg, log_dir, device,
                 current_phase_switch_s: float = 0.0,
                 warmup_s: float = 2.0,
                 phase_label: str = "Phase"):
        super().__init__(env, train_cfg, log_dir, device)
        self._switch_s = current_phase_switch_s
        self._mask_buf: list[torch.Tensor] = []
        self._cur_phase_idx: torch.Tensor | None = None
        self._phase_label = phase_label

        base_env = env.unwrapped
        step_dt = base_env.step_dt
        runner = self

        # Desync 초기화 (warmup 범위)
        warmup_steps = int(warmup_s / step_dt)
        base_env.episode_length_buf[:] = torch.randint_like(
            base_env.episode_length_buf, high=warmup_steps
        )
        print(f"[{phase_label}] desync: episode_length_buf randomized in [0, {warmup_steps})")

        # process_env_step 패치: 이전 Phase reward = 0
        _orig_process = self.alg.process_env_step

        def _patched_process(rewards, dones, infos):
            elapsed = base_env.episode_length_buf.float() * step_dt
            not_cur = (elapsed <= runner._switch_s)
            cur_mask = (~not_cur).float().to(rewards.device).view(-1, *([1] * (rewards.dim() - 1)))
            rewards = rewards * cur_mask
            runner._mask_buf.append(not_cur.to(runner.device))
            return _orig_process(rewards, dones, infos)

        self.alg.process_env_step = _patched_process

        # compute_returns 패치: 이전 Phase advantage = 0, 현재 Phase index 추출
        _orig_compute = self.alg.compute_returns

        def _patched_compute(*args, **kwargs):
            result = _orig_compute(*args, **kwargs)
            if len(runner._mask_buf) == runner.num_steps_per_env:
                mask = torch.stack(runner._mask_buf, dim=0).unsqueeze(-1)
                runner.alg.storage.advantages[mask.expand_as(runner.alg.storage.advantages)] = 0.0
                is_cur = (~mask.squeeze(-1)).reshape(-1)
                runner._cur_phase_idx = is_cur.nonzero().squeeze(-1)
                n_cur = runner._cur_phase_idx.shape[0]
                n_total = is_cur.shape[0]
                print(f"[{runner._phase_label}] entries: {n_cur} / {n_total} ({100*n_cur//n_total}%)")
            runner._mask_buf.clear()
            return result

        self.alg.compute_returns = _patched_compute

        # alg.update 패치: 현재 Phase 데이터만 mini-batch 구성
        _orig_update = self.alg.update
        storage = self.alg.storage

        def _patched_update():
            if runner._cur_phase_idx is None or len(runner._cur_phase_idx) == 0:
                storage.clear()
                return {}

            idx = runner._cur_phase_idx.to(runner.device)
            num_mini_batches = runner.alg.num_mini_batches

            obs_all  = storage.observations.flatten(0, 1)
            priv_all = storage.privileged_observations.flatten(0, 1) if storage.privileged_observations is not None else obs_all
            act_all  = storage.actions.flatten(0, 1)
            val_all  = storage.values.flatten(0, 1)
            ret_all  = storage.returns.flatten(0, 1)
            log_all  = storage.actions_log_prob.flatten(0, 1)
            adv_all  = storage.advantages.flatten(0, 1)
            mu_all   = storage.mu.flatten(0, 1)
            sig_all  = storage.sigma.flatten(0, 1)

            obs_c  = obs_all[idx];  priv_c = priv_all[idx]
            act_c  = act_all[idx];  val_c  = val_all[idx]
            ret_c  = ret_all[idx];  log_c  = log_all[idx]
            adv_c  = adv_all[idx];  mu_c   = mu_all[idx];  sig_c = sig_all[idx]

            batch_size = len(idx)
            mb_size = batch_size // num_mini_batches

            def _cur_gen(num_mb, num_ep):
                for _ in range(num_ep):
                    perm = torch.randperm(batch_size, device=runner.device)
                    for i in range(num_mb):
                        s = perm[i * mb_size: (i + 1) * mb_size]
                        yield (obs_c[s], priv_c[s], act_c[s],
                               val_c[s], adv_c[s], ret_c[s],
                               log_c[s], mu_c[s], sig_c[s],
                               (None, None), None, None)

            _orig_gen = storage.mini_batch_generator
            storage.mini_batch_generator = _cur_gen
            result = _orig_update()
            storage.mini_batch_generator = _orig_gen
            runner._cur_phase_idx = None
            return result

        self.alg.update = _patched_update


@hydra_task_config(args_cli.task, args_cli.agent)
def main(env_cfg: ManagerBasedRLEnvCfg | DirectRLEnvCfg | DirectMARLEnvCfg, agent_cfg: RslRlOnPolicyRunnerCfg):
    agent_cfg = cli_args.update_rsl_rl_cfg(agent_cfg, args_cli)
    env_cfg.scene.num_envs = args_cli.num_envs if args_cli.num_envs is not None else env_cfg.scene.num_envs
    agent_cfg.max_iterations = args_cli.max_iterations if args_cli.max_iterations is not None else agent_cfg.max_iterations
    env_cfg.seed = agent_cfg.seed
    env_cfg.sim.device = args_cli.device if args_cli.device is not None else env_cfg.sim.device

    # 제공된 checkpoint로 학습 Phase 자동 결정
    checkpoints = [
        args_cli.phase1_checkpoint,
        args_cli.phase2_checkpoint,
        args_cli.phase3_checkpoint,
    ]
    num_injected = sum(1 for c in checkpoints if c is not None)
    current_phase = num_injected + 1
    switch_times = [args_cli.phase1_switch_s, args_cli.phase2_switch_s, args_cli.phase3_switch_s]
    current_switch_s = switch_times[num_injected - 1] if num_injected > 0 else 0.0

    print(f"\n[Curriculum] 학습 Phase: {current_phase}")
    print(f"[Curriculum] Inject: Phase 1~{num_injected}, 학습: Phase {current_phase}")
    if num_injected > 0:
        print(f"[Curriculum] current_switch_s: {current_switch_s:.1f}s\n")

    log_root_path = os.path.abspath(os.path.join("logs", "rsl_rl", agent_cfg.experiment_name))
    log_dir = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    if agent_cfg.run_name:
        log_dir += f"_{agent_cfg.run_name}"
    log_dir = os.path.join(log_root_path, log_dir)

    env = gym.make(args_cli.task, cfg=env_cfg, render_mode="rgb_array" if args_cli.video else None)
    if isinstance(env.unwrapped, DirectMARLEnv):
        env = multi_agent_to_single_agent(env)

    if args_cli.video:
        env = gym.wrappers.RecordVideo(env, **{
            "video_folder": os.path.join(log_dir, "videos", "train"),
            "step_trigger": lambda step: step % args_cli.video_interval == 0,
            "video_length": args_cli.video_length,
            "disable_logger": True,
        })

    base_env = env.unwrapped
    env = RslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)

    # Policy 저장용 attribute 초기화
    base_env._policies = []       # [(policy, start_s, end_s), ...]
    base_env._cached_obs = None
    base_env._phase4_warmup_s = args_cli.phase4_warmup_s

    _orig_step = base_env.step

    def _injected_step(action: torch.Tensor):
        elapsed = base_env.episode_length_buf.float() * base_env.step_dt
        if base_env._cached_obs is not None:
            for policy, start_s, end_s in base_env._policies:
                mask = (elapsed >= start_s) & (elapsed < end_s)
                if torch.any(mask):
                    action = action.clone()
                    with torch.inference_mode():
                        action[mask] = policy(base_env._cached_obs)[mask]
        result = _orig_step(action)
        obs_dict = result[0]
        base_env._cached_obs = obs_dict.get("policy", obs_dict) if isinstance(obs_dict, dict) else obs_dict
        return result

    _orig_reset = base_env.reset

    def _injected_reset(seed=None, options=None):
        obs, info = _orig_reset(seed=seed, options=options)
        base_env._cached_obs = obs.get("policy", obs) if isinstance(obs, dict) else obs
        return obs, info

    base_env.step = _injected_step
    base_env.reset = _injected_reset

    # Checkpoint 로드 및 injection 등록
    policy_switch_times = [2.0] + switch_times  # [warmup_end, p1_end, p2_end, p3_end]

    for i, ckpt_path in enumerate(checkpoints):
        if ckpt_path is None:
            break
        full_path = retrieve_file_path(ckpt_path)
        runner_i = OnPolicyRunner(env, agent_cfg.to_dict(), log_dir=None, device=agent_cfg.device)
        runner_i.load(full_path)
        policy_i = runner_i.get_inference_policy(device=base_env.device)

        start_s = policy_switch_times[i]
        # Phase 3 (마지막 주입 Phase)이면 warmup 연장
        if i == num_injected - 1 and current_phase == 4:
            end_s = switch_times[i] + args_cli.phase4_warmup_s
        else:
            end_s = switch_times[i]

        base_env._policies.append((policy_i, start_s, end_s))
        print(f"[INFO] Phase {i+1} policy loaded: {full_path}")
        print(f"[INFO]   injection: {start_s:.1f}s <= t < {end_s:.1f}s")

    # 학습 runner
    resume_path = None
    if agent_cfg.resume:
        resume_path = get_checkpoint_path(log_root_path, agent_cfg.load_run, agent_cfg.load_checkpoint)

    os.makedirs(log_dir, exist_ok=True)
    dump_yaml(os.path.join(log_dir, "params", "env.yaml"), env_cfg)
    dump_yaml(os.path.join(log_dir, "params", "agent.yaml"), agent_cfg)
    dump_pickle(os.path.join(log_dir, "params", "env.pkl"), env_cfg)
    dump_pickle(os.path.join(log_dir, "params", "agent.pkl"), agent_cfg)

    if num_injected == 0:
        # Phase 1: 표준 runner
        runner = OnPolicyRunner(env, agent_cfg.to_dict(), log_dir=log_dir, device=agent_cfg.device)
    else:
        runner = PhaseMaskedRunner(
            env, agent_cfg.to_dict(), log_dir=log_dir, device=agent_cfg.device,
            current_phase_switch_s=current_switch_s,
            phase_label=f"Phase{current_phase}",
        )

    if resume_path:
        print(f"[INFO] Resuming from: {resume_path}")
        runner.load(resume_path)

    runner.learn(num_learning_iterations=agent_cfg.max_iterations, init_at_random_ep_len=False)
    env.close()


if __name__ == "__main__":
    main()
    simulation_app.close()
