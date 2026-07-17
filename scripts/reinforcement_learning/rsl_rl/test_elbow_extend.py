"""
팔꿈치 펴기 단독 검증 스크립트
================================
G1 서있는 자세에서:
  Phase A (0~150  step): 팔꿈치 굽히기 (elbow_pitch 0.0 → 1.2 rad)
  Phase B (150~300step): 팔꿈치 펴기  (elbow_pitch 1.2 → 0.0 rad)
  Phase C (300~    step): 완전히 핀 자세 유지

목적: Phase 3에서 팔꿈치 펴기가 안 되는 원인 파악
      (stiffness/effort_limit_sim 설정이 실제로 작동하는지 확인)

실행: ./isaaclab.sh -p scripts/reinforcement_learning/rsl_rl/test_elbow_extend.py
"""

import argparse
import torch

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description="G1 elbow extension test (standing)")
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()

app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

import gymnasium as gym
import isaaclab_tasks  # noqa: F401
from isaaclab_tasks.utils import parse_env_cfg

TASK       = "Isaac-Velocity-Flat-G1-v0"
RAMP_STEPS = 150
BEND_START  = 0
EXTEND_START = 150
HOLD_START   = 300

# 팔꿈치만 굽혔다 펴는 타겟 (나머지는 기본 서있는 자세 유지)
STANDING_TARGETS = {
    "elbow_pitch": 0.0,
}
BENT_TARGETS = {
    "elbow_pitch": 1.2,   # 약 69° 굽힘
}
EXTENDED_TARGETS = {
    "elbow_pitch": 0.0,   # 완전히 펴기
}


def build_target_from_current(robot, overrides: dict, device) -> torch.Tensor:
    """현재 관절 위치를 기준으로 overrides만 변경."""
    jnames = robot.joint_names
    pos = robot.data.joint_pos[0].clone()
    for i, name in enumerate(jnames):
        for key, val in overrides.items():
            if key in name:
                pos[i] = val
                break
    return pos


def smooth(from_t: torch.Tensor, to_t: torch.Tensor,
           step: int, phase_start: int) -> torch.Tensor:
    alpha = min(1.0, (step - phase_start) / RAMP_STEPS)
    return from_t * (1.0 - alpha) + to_t * alpha


def main():
    env_cfg = parse_env_cfg(TASK, device=args_cli.device, num_envs=1)
    env_cfg.episode_length_s = 200.0

    # 팔꿈치 stiffness 크게 올리기 (effort_limit_sim은 이미 설정된 값 사용)
    try:
        arm_act = env_cfg.scene.robot.actuators["arms"]
        arm_act.stiffness = {
            ".*_elbow_pitch_joint":    300.0,
            ".*_shoulder_pitch_joint": 100.0,
        }
        print("✓ elbow stiffness=300 설정")
    except Exception as e:
        print(f"⚠ actuator 설정 실패: {e}")

    env = gym.make(TASK, cfg=env_cfg)
    obs, _ = env.reset()

    unwrapped  = env.unwrapped
    robot      = unwrapped.scene["robot"]
    jnames     = robot.joint_names
    device     = unwrapped.device
    decimation = unwrapped.cfg.decimation
    physics_dt = unwrapped.physics_dt

    ep_idx = [i for i, n in enumerate(jnames) if "elbow_pitch" in n]
    sp_idx = [i for i, n in enumerate(jnames) if "shoulder_pitch" in n]

    print("\n" + "="*60)
    print("  G1 팔꿈치 펴기 단독 테스트 (서있는 자세)")
    print(f"  Phase A (  0~149): elbow 0.0 → 1.2 rad (굽히기)")
    print(f"  Phase B (150~299): elbow 1.2 → 0.0 rad (펴기)")
    print(f"  Phase C (300~   ): elbow 0.0 유지 (확인)")
    print("="*60 + "\n")

    # 초기 타겟 (기본 서있는 자세 관절값 사용)
    init_pos  = robot.data.joint_pos[0].clone()
    target_bent     = init_pos.clone()
    target_extended = init_pos.clone()
    for idx in ep_idx:
        target_bent[idx]     = 1.2
        target_extended[idx] = 0.0

    step = 0
    prev_target = init_pos.clone()

    while simulation_app.is_running():

        if step < EXTEND_START:
            target = smooth(init_pos, target_bent, step, BEND_START)
            label  = "PhaseA-BEND"
            tgt_ep = min(1.2, 1.2 * step / RAMP_STEPS)
        elif step < HOLD_START:
            target = smooth(target_bent, target_extended, step, EXTEND_START)
            label  = "PhaseB-EXTEND"
            tgt_ep = max(0.0, 1.2 * (1.0 - (step - EXTEND_START) / RAMP_STEPS))
        else:
            target = target_extended
            label  = "PhaseC-HOLD"
            tgt_ep = 0.0

        robot.set_joint_position_target(target.unsqueeze(0))
        unwrapped.scene.write_data_to_sim()
        for _ in range(decimation):
            unwrapped.sim.step()
        unwrapped.scene.update(physics_dt * decimation)

        if step % 20 == 0:
            jp = robot.data.joint_pos[0]
            ep = jp[ep_idx].mean().item() if ep_idx else float("nan")
            sp = jp[sp_idx].mean().item() if sp_idx else float("nan")
            h  = robot.data.root_pos_w[0, 2].item()

            gap = ep - tgt_ep
            status = "✓" if abs(gap) < 0.05 else ("▲" if gap > 0 else "▼")

            print(f"[{step:4d}|{label}]  h={h:.3f}m"
                  f"  elbow={ep:+.3f} (목표{tgt_ep:+.2f}) {status}"
                  f"  어깨={sp:+.3f}")

            if step == EXTEND_START:
                print("\n" + "-"*50)
                print("  >>> Phase B: 팔꿈치 펴기 시작 <<<")
                print("-"*50 + "\n")
            elif step == HOLD_START:
                print("\n" + "-"*50)
                if abs(ep) < 0.1:
                    print("  >>> Phase C: 팔꿈치 완전히 핌 ✓ <<<")
                else:
                    print(f"  >>> Phase C: 팔꿈치 미달 ep={ep:.3f} (목표 0.0) ✗ <<<")
                print("-"*50 + "\n")

        step += 1

    env.close()


if __name__ == "__main__":
    main()
