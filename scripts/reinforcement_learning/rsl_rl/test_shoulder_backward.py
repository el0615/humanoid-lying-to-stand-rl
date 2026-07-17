"""
G1 shoulder_pitch 도달 가능 여부 검증 스크립트
=============================================
서있는 G1 로봇에서 shoulder_pitch = +1.40 rad (팔 뒤로 젖히기)가
물리적으로 가능한지 확인하는 단독 테스트.

확인된 사실 (v38):
  G1에서 양(+)의 shoulder_pitch = 팔 뒤로
  G1에서 음(-)의 shoulder_pitch = 팔 앞으로
  → 기본값 +1.40 rad 사용 (팔을 뒤로 젖히는 올바른 방향)

실행:
    python scripts/reinforcement_learning/rsl_rl/test_shoulder_backward.py
"""

import argparse
import torch

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description="G1 shoulder_pitch backward reach test")
parser.add_argument("--target_sp", type=float, default=+1.40,
                    help="shoulder_pitch 목표값 [rad] (default: +1.40, 양수=팔 뒤로)")
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()

app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

import gymnasium as gym
import isaaclab_tasks  # noqa: F401
from isaaclab_tasks.utils import parse_env_cfg

TASK      = "Isaac-Velocity-Flat-G1-Play-v0"   # 서있는 상태로 시작하는 G1 태스크
TARGET_SP = args_cli.target_sp                  # 목표 shoulder_pitch [rad]
ACTION_SCALE = 0.5                              # JointPositionActionCfg scale=0.5


def main():
    env_cfg = parse_env_cfg(TASK, device=args_cli.device, num_envs=1)
    env_cfg.episode_length_s = 30.0
    env = gym.make(TASK, cfg=env_cfg)

    obs, _ = env.reset()
    robot = env.unwrapped.scene["robot"]
    jnames = robot.joint_names

    # shoulder_pitch 인덱스 확인
    sp_idx = [i for i, n in enumerate(jnames) if "shoulder_pitch" in n]
    if not sp_idx:
        print("[ERROR] shoulder_pitch 관절을 찾을 수 없습니다.")
        env.close(); return

    print("\n" + "="*60)
    print(f"  shoulder_pitch 관절: {[jnames[i] for i in sp_idx]}")
    print(f"  목표값            : {TARGET_SP} rad  (양수=팔 뒤로)")
    print(f"  필요 action 값    : {TARGET_SP / ACTION_SCALE:.3f}  (scale={ACTION_SCALE})")
    print(f"  URDF 상한 한계    : +2.6704 rad  →  목표 {TARGET_SP} rad 는 여유롭게 범위 내")
    print("="*60 + "\n")

    num_actions = env.action_space.shape[-1]
    action = torch.zeros(1, num_actions, device=env.unwrapped.device)

    # shoulder_pitch 만 목표 설정, 나머지 0 (서있는 기본 자세 유지)
    for i in sp_idx:
        action[0, i] = TARGET_SP / ACTION_SCALE  # ex) +1.40 / 0.5 = +2.80

    print(f"[START] shoulder_pitch 향해 action={TARGET_SP/ACTION_SCALE:.2f} 지속 인가...")
    print(f"  → PD controller 가 {TARGET_SP} rad 로 수렴하면 물리적으로 달성 가능 (팔이 뒤로 젖혀져야 함)\n")

    step = 0
    while simulation_app.is_running():
        with torch.inference_mode():
            obs, _, terminated, truncated, _ = env.step(action)

        if step % 50 == 0:
            jp = robot.data.joint_pos[0]
            sp_left  = jp[sp_idx[0]].item() if len(sp_idx) > 0 else float("nan")
            sp_right = jp[sp_idx[1]].item() if len(sp_idx) > 1 else float("nan")
            print(f"[step {step:5d}]  left_sp={sp_left:+.4f} rad  |  right_sp={sp_right:+.4f} rad"
                  f"  |  target={TARGET_SP}")

        if terminated[0] or truncated[0]:
            obs, _ = env.reset()
            step = 0
            print("\n[INFO] 에피소드 종료 → 리셋\n")
            continue

        step += 1

    env.close()


if __name__ == "__main__":
    main()
