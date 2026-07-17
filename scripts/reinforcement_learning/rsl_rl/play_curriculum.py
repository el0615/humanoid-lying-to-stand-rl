"""Generalized curriculum play script for G1 get-up phases.

제공된 체크포인트 수에 따라 자동으로 Phase 전환:
  - phase1만              → Phase 1 policy로 전체 실행
  - phase1 + phase2       → t < phase1_switch_s: Phase 1, 이후: Phase 2
  - phase1 + phase2 + ... → switch_s 기준으로 순차 전환

Usage:
  # Phase 1만
  python play_curriculum.py --task G1-JointCommand-Phase1-v0 \\
    --phase1_checkpoint logs/.../model.pt

  # Phase 1~4 전체
  python play_curriculum.py --task G1-JointCommand-Phase4-v0 \\
    --phase1_checkpoint logs/.../phase1.pt \\
    --phase2_checkpoint logs/.../phase2.pt \\
    --phase3_checkpoint logs/.../phase3.pt \\
    --phase4_checkpoint logs/.../phase4.pt
"""

import argparse
import sys

from isaaclab.app import AppLauncher

import cli_args  # isort: skip

parser = argparse.ArgumentParser(description="Generalized curriculum play for G1 get-up.")
parser.add_argument("--video", action="store_true", default=False)
parser.add_argument("--video_length", type=int, default=200)
parser.add_argument("--num_envs", type=int, default=None)
parser.add_argument("--task", type=str, default=None)
parser.add_argument("--agent", type=str, default="rsl_rl_cfg_entry_point")
parser.add_argument("--seed", type=int, default=None)
parser.add_argument("--real-time", action="store_true", default=False)
parser.add_argument("--print_height", action="store_true", default=False)
parser.add_argument("--print_joint", action="store_true", default=False,
                    help="각 Phase 종료 시점 목표 vs 실제 관절각 비교 출력 [rad]")
parser.add_argument("--joint_fig", type=str, default=None, metavar="PATH",
                    help="관절각 비교 heatmap을 PNG로 저장할 경로 (예: joint_error.png)")

parser.add_argument("--phase1_checkpoint", type=str, default=None)
parser.add_argument("--phase2_checkpoint", type=str, default=None)
parser.add_argument("--phase3_checkpoint", type=str, default=None)
parser.add_argument("--phase4_checkpoint", type=str, default=None)

parser.add_argument("--phase1_switch_s", type=float, default=7.0,  help="Phase 1 종료 시각 (warmup 포함)")
parser.add_argument("--phase2_switch_s", type=float, default=13.0, help="Phase 2 종료 시각")
parser.add_argument("--phase3_switch_s", type=float, default=19.0, help="Phase 3 종료 시각")

cli_args.add_rsl_rl_args(parser)
AppLauncher.add_app_launcher_args(parser)
args_cli, hydra_args = parser.parse_known_args()

if args_cli.video:
    args_cli.enable_cameras = True
sys.argv = [sys.argv[0]] + hydra_args

app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

import bisect
import math
import os
import time

import gymnasium as gym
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
from isaaclab_tasks.manager_based.locomotion.velocity.config.g1.joint_command_mdp_v2 import (
    PHASE_TARGETS,
    COMMAND_JOINT_NAMES,
)

torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True
torch.backends.cudnn.deterministic = False
torch.backends.cudnn.benchmark = False


_SNAPSHOT_TIMES = [6.5, 12.5, 18.5, 25.0]
_PHASE_LABELS   = ["Phase 1", "Phase 2", "Phase 3", "Phase 4"]


def _print_joint_comparison(phase_label: str, snap_t: float, joint_names: list, joint_pos_np, phase_idx: int) -> dict:
    """터미널에 비교표 출력하고, {jname: {target, actual, error}} dict 반환."""
    targets = PHASE_TARGETS[phase_idx]["joints"]
    name_to_idx = {n: i for i, n in enumerate(joint_names)}

    print(f"\n{'='*68}")
    print(f"  {phase_label} 종료 (t ≈ {snap_t:.1f}s)  목표 vs 실제 관절각 [rad]")
    print(f"{'='*68}")
    print(f"  {'Joint':<33} {'Target':>8} {'Actual':>8} {'Error':>8}")
    print(f"  {'-'*63}")

    data = {}
    errors = []
    for jname, target_rad in targets.items():
        if jname not in name_to_idx:
            continue
        actual_rad = float(joint_pos_np[name_to_idx[jname]])
        error      = actual_rad - target_rad
        errors.append(abs(error))
        data[jname] = {"target": target_rad, "actual": actual_rad, "error": error}
        print(f"  {jname:<33} {target_rad:>8.4f} {actual_rad:>8.4f} {error:>+8.4f}")

    if errors:
        print(f"  {'-'*63}")
        print(f"  {'MAE [rad]':<33} {'':>8} {'':>8} {sum(errors)/len(errors):>8.4f}")
    print()
    return data


def _plot_joint_comparison(snapshots_data: dict, save_path: str):
    import os
    import matplotlib.pyplot as plt
    import matplotlib.colors as mc
    import numpy as np

    base, ext = os.path.splitext(save_path)
    ext = ext or ".png"

    error_cmap = plt.cm.RdBu_r

    for phase_idx in sorted(snapshots_data):
        data = snapshots_data[phase_idx]

        joints  = list(data.keys())
        targets = np.array([data[j]["target"] for j in joints])
        errors  = np.array([data[j]["error"]  for j in joints])
        n = len(joints)

        e_max = max(abs(errors).max(), 0.01)
        enorm = mc.Normalize(vmin=-e_max, vmax=e_max)

        fig, ax = plt.subplots(figsize=(7, max(4, n * 0.52)))

        # 목표 컬럼: 연한 회색 배경 (색 없음)
        ax.imshow(np.full((n, 1), 0.93), cmap="gray", vmin=0, vmax=1,
                  extent=[-0.5, 0.5, n - 0.5, -0.5], aspect="auto")

        # 오차 컬럼: RdBu 컬러맵
        im = ax.imshow(errors.reshape(-1, 1), cmap=error_cmap, norm=enorm,
                       extent=[0.5, 1.5, n - 0.5, -0.5], aspect="auto")

        ax.axvline(0.5, color="white", linewidth=2)

        for i in range(n):
            # 목표: 항상 검정 텍스트
            ax.text(0, i, f"{targets[i]:.3f}", ha="center", va="center",
                    fontsize=9, color="black", fontweight="bold")
            # 오차: 밝기 기반 텍스트 색
            rgba = error_cmap(enorm(errors[i]))
            brightness = 0.299 * rgba[0] + 0.587 * rgba[1] + 0.114 * rgba[2]
            ax.text(1, i, f"{errors[i]:+.3f}", ha="center", va="center",
                    fontsize=9, color="white" if brightness < 0.45 else "black", fontweight="bold")

        ax.set_xlim(-0.5, 1.5)
        ax.set_ylim(n - 0.5, -0.5)
        ax.set_xticks([0, 1])
        ax.set_xticklabels(["Target [rad]", "Error [rad]"], fontsize=11, fontweight="bold")
        ax.xaxis.tick_top()
        ax.xaxis.set_label_position("top")
        ax.set_yticks(range(n))
        ax.set_yticklabels(joints, fontsize=9)
        ax.tick_params(left=False, top=False)

        cbar = plt.colorbar(im, ax=ax, shrink=0.8, pad=0.02)
        cbar.set_label("Error [rad]", fontsize=10)

        mae = float(np.mean(np.abs(errors)))
        ax.set_title(f"Phase {phase_idx + 1}  —  MAE = {mae:.4f} rad",
                     fontsize=13, fontweight="bold", pad=28)

        out_path = f"{base}_phase{phase_idx + 1}{ext}"
        plt.tight_layout()
        plt.savefig(out_path, dpi=150, bbox_inches="tight")
        print(f"[INFO] Saved: {out_path}")
        plt.close()


@hydra_task_config(args_cli.task, args_cli.agent)
def main(env_cfg: ManagerBasedRLEnvCfg | DirectRLEnvCfg | DirectMARLEnvCfg, agent_cfg: RslRlOnPolicyRunnerCfg):
    agent_cfg = cli_args.update_rsl_rl_cfg(agent_cfg, args_cli)
    env_cfg.scene.num_envs = args_cli.num_envs if args_cli.num_envs is not None else env_cfg.scene.num_envs
    env_cfg.seed = agent_cfg.seed
    env_cfg.sim.device = args_cli.device if args_cli.device is not None else env_cfg.sim.device

    # 제공된 체크포인트 목록 구성
    ckpt_args = [
        ("Phase 1", args_cli.phase1_checkpoint),
        ("Phase 2", args_cli.phase2_checkpoint),
        ("Phase 3", args_cli.phase3_checkpoint),
        ("Phase 4", args_cli.phase4_checkpoint),
    ]
    checkpoints = [(name, path) for name, path in ckpt_args if path is not None]

    if not checkpoints:
        print("[ERROR] At least one checkpoint must be provided!")
        return

    # switch_s 리스트: i번째 policy가 끝나는 시각
    # ex) Phase 1 policy는 t < phase1_switch_s 까지 사용
    all_switch_s = [args_cli.phase1_switch_s, args_cli.phase2_switch_s, args_cli.phase3_switch_s]
    # checkpoints가 N개이면 switch_s는 N-1개 (마지막 policy는 끝까지 사용)
    switch_s = all_switch_s[: len(checkpoints) - 1]

    log_dir = os.path.dirname(retrieve_file_path(checkpoints[0][1]))

    env = gym.make(args_cli.task, cfg=env_cfg, render_mode="rgb_array" if args_cli.video else None)
    if isinstance(env.unwrapped, DirectMARLEnv):
        env = multi_agent_to_single_agent(env)

    if args_cli.video:
        env = gym.wrappers.RecordVideo(env, **{
            "video_folder": os.path.join(log_dir, "videos", "play"),
            "step_trigger": lambda step: step == 0,
            "video_length": args_cli.video_length,
            "disable_logger": True,
        })

    env = RslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)
    base_env = env.unwrapped

    # 모든 policy 로드
    policies = []
    for name, ckpt_path in checkpoints:
        full_path = retrieve_file_path(ckpt_path)
        print(f"[INFO] Loading {name}: {full_path}")
        runner = OnPolicyRunner(env, agent_cfg.to_dict(), log_dir=None, device=agent_cfg.device)
        runner.load(full_path)
        policies.append(runner.get_inference_policy(device=base_env.device))

    print(f"\n[INFO] {len(policies)}개 policy 로드 완료: {[n for n, _ in checkpoints]}")
    for i, s in enumerate(switch_s):
        print(f"[INFO]   {checkpoints[i][0]} → {checkpoints[i+1][0]} 전환: t = {s:.1f}s")

    def get_policy(elapsed_scalar: float):
        """시각 기반 policy 선택. bisect로 O(log N) 탐색."""
        idx = bisect.bisect_right(switch_s, elapsed_scalar)
        return policies[min(idx, len(policies) - 1)]

    def phase_name(elapsed_scalar: float) -> str:
        idx = bisect.bisect_right(switch_s, elapsed_scalar)
        return checkpoints[min(idx, len(checkpoints) - 1)][0]

    # Desync 초기화
    warmup_s = 2.0
    step_dt = base_env.step_dt
    warmup_steps = int(warmup_s / step_dt)
    base_env.episode_length_buf[:] = torch.randint_like(
        base_env.episode_length_buf, high=warmup_steps
    )
    print(f"[INFO] Desync: episode_length_buf randomized in [0, {warmup_steps})\n")

    # print_height 세팅
    if args_cli.print_height:
        robot = base_env.scene["robot"]
        torso_idx  = next((i for i, n in enumerate(robot.data.body_names) if n == "torso_link"), None)
        pelvis_idx = next((i for i, n in enumerate(robot.data.body_names) if n == "pelvis"), None)
        _last_print = 0.0

    snapped = set()
    snapshots_data = {}
    prev_elap = 0.0

    obs, _ = env.get_observations()

    while simulation_app.is_running():
        start_time = time.time()
        elapsed = base_env.episode_length_buf.float() * step_dt
        elapsed_val = elapsed[0].item()

        with torch.inference_mode():
            policy = get_policy(elapsed_val)
            actions = policy(obs)
            obs, _, dones, _ = env.step(actions)

            if dones.any():
                snapped.clear()
                base_env.episode_length_buf[:] = torch.randint_like(
                    base_env.episode_length_buf, high=warmup_steps
                )

        if args_cli.print_joint or args_cli.joint_fig:
            robot = base_env.scene["robot"]
            jnames = list(robot.data.joint_names)
            for i, snap_t in enumerate(_SNAPSHOT_TIMES):
                if i not in snapped and prev_elap < snap_t <= elapsed_val:
                    jpos = robot.data.joint_pos[0].cpu().numpy()
                    data = _print_joint_comparison(_PHASE_LABELS[i], snap_t, jnames, jpos, i)
                    snapshots_data[i] = data
                    snapped.add(i)
            if args_cli.joint_fig and len(snapshots_data) == len(_SNAPSHOT_TIMES):
                _plot_joint_comparison(snapshots_data, args_cli.joint_fig)
                snapshots_data.clear()

        prev_elap = elapsed_val

        if args_cli.print_height and (time.time() - _last_print) >= 1.0:
            robot = base_env.scene["robot"]
            torso_z  = robot.data.body_com_pos_w[0, torso_idx, 2].item() if torso_idx is not None else 0.0
            pelvis_z = robot.data.body_com_pos_w[0, pelvis_idx, 2].item() if pelvis_idx is not None else 0.0
            upright  = -robot.data.projected_gravity_b[0, 2].item()
            print(
                f"[t {elapsed_val:6.2f}s] [{phase_name(elapsed_val):8s}] "
                f"pelvis: {pelvis_z:.3f}m  torso: {torso_z:.3f}m  upright: {upright:.2f}"
            )
            _last_print = time.time()

        if args_cli.real_time:
            sleep_time = step_dt - (time.time() - start_time)
            if sleep_time > 0:
                time.sleep(sleep_time)

    env.close()


if __name__ == "__main__":
    main()
    simulation_app.close()
