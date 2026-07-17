"""
G1 누운 자세 Phase 0~2 검증 (Phase 1 제거 / Phase 2a·2b 분리)
======================================================
Phase 0.5 (  0~149): shoulder_roll 벌리기 (발목 -0.10 유지)
Phase 2a  (150~449): 고관절+팔+팔꿈치 동시
  - hip -0.55→-1.40 / sp 0→1.75(100°) / ep 0.20→1.0(57°굽힘)
  - ankle -0.10 유지 (발바닥 전면 밀착)
Phase 2b  (450~599): 90° 초과 동시 동작
  - hip -1.40→-2.09 / sp 1.75 유지
  - ep 1.0→0.0 (팔꿈치 신전=손 지면 밀기)
  - ank -0.10→-0.40 (발목 재굽힘)

실행: ./isaaclab.sh -p scripts/reinforcement_learning/rsl_rl/test_supine_phase1.py
"""

import argparse
import time
import torch
from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description="G1 supine Phase 2a/2b test")
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()
app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

import gymnasium as gym
import isaaclab_tasks  # noqa: F401
from isaaclab_tasks.utils import parse_env_cfg

TASK = "Isaac-G1-Standup-Isolated-v0"

# ── 재생 속도 ─────────────────────────────────────────────────────────────────
# SLOWDOWN = 1.0: 실제 현실 속도  /  3.0: 3배 느리게  /  5.0: 5배 느리게
SLOWDOWN       = 4.0   # 4배 슬로우모션 (단계별 자세 관찰용)
PHASE_PAUSE_S  = 2.0   # 페이즈 전환 시 일시정지 (초)
PRINT_INTERVAL = 10    # 몇 스텝마다 출력할지

# ── 타이밍 ────────────────────────────────────────────────────────────────────
PHASE2A_START   = 150   # Phase 0.5 직후 → Phase 2a 바로 진입
PHASE2B_START   = 450   # Phase 2b: 90° 초과 (팔꿈치 신전 + 발목 재굽힘)
PHASE2B_END     = 600
PHASE_SQ_START  = 600   # Phase Squat: 팔 앞으로 + 안정적 쪼그라 앉기
PHASE_SQ_END    = 800   # A안 최종 목표

PHASE2A_RAMP  = 300   # Phase 2a 전체 길이 (hip+arm+elbow 동시)
PHASE2B_RAMP  = 150   # Phase 2b 전체 길이
PHASE_SQ_RAMP = 200   # Phase Squat 전체 길이

# ── 안전 ─────────────────────────────────────────────────────────────────────
P2_H_TRIGGER = 0.18   # 몸체 너무 높이 뜨면 어깨 잠금

_MIRROR_KEYS = {"hip_roll", "shoulder_roll"}

# ── 각 Phase 목표 ─────────────────────────────────────────────────────────────
PHASE05_INIT = {
    "hip_pitch": -0.55, "knee": 1.75, "hip_roll": 0.00, "hip_yaw": 0.00,
    "ankle_pitch": -0.10, "ankle_roll": 0.00, "torso_joint": 0.00,
    "shoulder_pitch": 0.00, "shoulder_roll": 0.15,
    "shoulder_yaw": 0.00, "elbow_pitch": 0.20, "elbow_roll": 0.00,
}
PHASE05 = {
    "hip_pitch": -0.55, "knee": 1.75, "hip_roll": 0.00, "hip_yaw": 0.00,
    "ankle_pitch": -0.10, "ankle_roll": 0.00, "torso_joint": 0.00,
    "shoulder_pitch": 0.00, "shoulder_roll": 0.40,
    "shoulder_yaw": 0.00, "elbow_pitch": 0.20, "elbow_roll": 0.00,
}
# Phase 2a 목표: 발목 FLAT 유지, hip/sp 100°, ep 57°굽힘
PHASE2A = {
    "hip_pitch": -1.40, "knee": 2.20, "hip_roll": 0.10, "hip_yaw": 0.00,
    "ankle_pitch": -0.10,   # 발바닥 전면 밀착 유지
    "ankle_roll": 0.00, "torso_joint": 0.00,
    "shoulder_pitch": 1.75, "shoulder_roll": 0.35,  # 100°로 더 뒤로
    "shoulder_yaw": 0.00, "elbow_pitch": 1.00, "elbow_roll": 0.00,  # 57° 굽힘
}
# Phase 2b 목표: 고관절 최대 + 팔꿈치 신전(손 지면 밀기) + 발목 재굽힘
PHASE2B = {
    "hip_pitch": -2.09, "knee": 2.50, "hip_roll": 0.10, "hip_yaw": 0.00,
    "ankle_pitch": -0.40,   # 고관절 깊은 굽힘 시 발목 재굽힘
    "ankle_roll": 0.00, "torso_joint": 0.00,
    "shoulder_pitch": 1.75, "shoulder_roll": 0.35,  # 유지
    "shoulder_yaw": 0.00, "elbow_pitch": 0.00, "elbow_roll": 0.00,  # 신전
}
# Phase Squat 목표: 팔을 앞으로 내리며 양 발바닥 밀착 쪼그라 앉기 (A안 최종 목표)
PHASE_SQUAT = {
    "hip_pitch": -1.20, "knee": 2.00, "hip_roll": 0.05, "hip_yaw": 0.00,
    "ankle_pitch": -0.35,   # 발바닥 전면 밀착 유지
    "ankle_roll": 0.00, "torso_joint": 0.00,
    "shoulder_pitch": -0.30, "shoulder_roll": 0.20,  # 팔 앞으로 (균형용)
    "shoulder_yaw": 0.00, "elbow_pitch": 0.30, "elbow_roll": 0.00,
}


def build_target(targets: dict, jnames: list, device) -> torch.Tensor:
    t = torch.zeros(len(jnames), device=device)
    for i, name in enumerate(jnames):
        for key, val in targets.items():
            if key in name:
                if key in _MIRROR_KEYS and "right" in name:
                    val = -val
                t[i] = val
                break
    return t


def lp(a: float, b: float, alpha: float) -> float:
    return a * (1.0 - alpha) + b * alpha


def lpt(a: torch.Tensor, b: torch.Tensor, alpha: float) -> torch.Tensor:
    return a * (1.0 - alpha) + b * alpha


def expand_joint_limits(robot):
    try:
        pv = robot.root_physx_view
        lim = pv.get_dof_limits()
        for i, name in enumerate(robot.joint_names):
            if "shoulder_pitch" in name:
                lim[:, i, 0] = -3.14; lim[:, i, 1] = 2.70
            elif "elbow_pitch" in name:
                lim[:, i, 0] = -0.50; lim[:, i, 1] = 2.70
            elif "shoulder_roll" in name:
                lim[:, i, 0] = -1.50; lim[:, i, 1] = 1.50
            elif "knee" in name:
                lim[:, i, 0] = -0.10; lim[:, i, 1] = 2.80
            elif "ankle_pitch" in name:
                lim[:, i, 0] = -1.50; lim[:, i, 1] = 1.50
        pv.set_dof_limits(lim)
        print("✓ joint limit 확장 완료")
    except Exception as e:
        print(f"⚠ joint limit 확장 실패: {e}")


def main():
    env_cfg = parse_env_cfg(TASK, device=args_cli.device, num_envs=1)
    env_cfg.episode_length_s = 400.0

    # 테스트용 초기 자세 (학습 init_state 일자 자세 → 발 접촉 자세로 override)
    env_cfg.scene.robot.init_state.joint_pos = {  # type: ignore[attr-defined]
        ".*_hip_pitch_joint":     -0.55,
        ".*_knee_joint":           1.75,
        ".*_hip_roll_joint":       0.0,
        ".*_hip_yaw_joint":        0.0,
        ".*_ankle_pitch_joint":   -0.10,
        ".*_ankle_roll_joint":     0.0,
        "torso_joint":             0.0,
        ".*_shoulder_pitch_joint": 0.00,
        ".*_shoulder_roll_joint":  0.15,
        ".*_shoulder_yaw_joint":   0.0,
        ".*_elbow_pitch_joint":    0.20,
        ".*_elbow_roll_joint":     0.0,
        ".*_five_joint": 0.0, ".*_three_joint": 0.0, ".*_six_joint": 0.0,
        "left_one_joint": 0.0, "right_one_joint": 0.0,
        "left_two_joint": 0.0, "right_two_joint": 0.0,
        ".*_zero_joint": 0.0, ".*_four_joint": 0.0,
    }

    try:
        arm = env_cfg.scene.robot.actuators["arms"]  # type: ignore[attr-defined]
        arm.stiffness = {
            ".*_shoulder_pitch_joint": 150.0,
            ".*_shoulder_roll_joint":   80.0,
            ".*_shoulder_yaw_joint":    40.0,
            ".*_elbow_pitch_joint":    500.0,
            ".*_elbow_roll_joint":      80.0,
        }
        arm.effort_limit_sim = 500
        print("✓ elbow stiffness=500, effort_limit=500")
    except Exception as e:
        print(f"⚠ arm 설정 실패: {e}")

    try:
        env_cfg.scene.robot.actuators["legs"].stiffness = {  # type: ignore[attr-defined]
            ".*_hip_pitch_joint": 200.0,
            ".*_knee_joint":      200.0,
        }
    except Exception as e:
        print(f"⚠ leg 설정 실패: {e}")

    try:
        env_cfg.scene.robot.actuators["feet"].stiffness = {  # type: ignore[attr-defined]
            ".*_ankle_pitch_joint": 150.0,
            ".*_ankle_roll_joint":   80.0,
        }
    except Exception as e:
        print(f"⚠ feet 설정 실패: {e}")

    env_cfg.events.randomize_joint_positions = None  # type: ignore[attr-defined]
    env_cfg.events.randomize_base_mass       = None  # type: ignore[attr-defined]
    env_cfg.events.randomize_friction        = None  # type: ignore[attr-defined]
    env_cfg.events.randomize_joint_param     = None  # type: ignore[attr-defined]
    env_cfg.events.reset_base.params["pose_range"]["yaw"] = (0.0, 0.0)
    env_cfg.events.reset_base.params["pose_range"]["x"]   = (0.0, 0.0)
    env_cfg.events.reset_base.params["pose_range"]["y"]   = (0.0, 0.0)

    env = gym.make(TASK, cfg=env_cfg)
    obs, _ = env.reset()

    unwrapped  = env.unwrapped
    robot      = unwrapped.scene["robot"]
    jnames     = robot.joint_names
    device     = unwrapped.device
    decimation = unwrapped.cfg.decimation
    physics_dt = unwrapped.physics_dt
    step_dt    = physics_dt * decimation

    expand_joint_limits(robot)

    T05i = build_target(PHASE05_INIT, jnames, device)
    T05  = build_target(PHASE05,      jnames, device)
    T2a  = build_target(PHASE2A,      jnames, device)
    T2b  = build_target(PHASE2B,      jnames, device)

    hip_idx  = [i for i, n in enumerate(jnames) if "hip_pitch"      in n]
    knee_idx = [i for i, n in enumerate(jnames) if "knee"           in n]
    ank_idx  = [i for i, n in enumerate(jnames) if "ankle_pitch"    in n]
    sp_idx   = [i for i, n in enumerate(jnames) if "shoulder_pitch" in n]
    ep_idx   = [i for i, n in enumerate(jnames) if "elbow_pitch"    in n]

    p2_sp_lock = None
    p2b_ep_start = 1.00
    p2b_entered  = False

    T_sq = build_target(PHASE_SQUAT, jnames, device)

    print("\n" + "="*72)
    print("  G1 누운 자세 → 쪼그라 앉기 (A안) 테스트")
    print(f"  Phase 0.5  (  0~{PHASE2A_START-1}): shoulder_roll 벌리기 (발목 -0.10 유지)")
    print(f"  Phase 2a   ({PHASE2A_START}~{PHASE2B_START-1}): hip+arm+elbow 동시 ({PHASE2A_RAMP}스텝)")
    print(f"    hip(-0.55→-1.40) + sp(0→1.75,100°) + ep(0.20→1.0,57°굽힘) + ank -0.10 유지")
    print(f"  Phase 2b   ({PHASE2B_START}~{PHASE2B_END-1}): 폭발 단계 ({PHASE2B_RAMP}스텝)")
    print(f"    hip(-1.40→-2.09) + sp 1.75 유지 + ep(1.0→0.0,신전) + ank(-0.10→-0.40)")
    print(f"  Phase Squat({PHASE_SQ_START}~{PHASE_SQ_END-1}): 팔 앞으로 + 쪼그라 앉기 ({PHASE_SQ_RAMP}스텝) [A안 목표]")
    print(f"    hip(-2.09→-1.20) + sp(1.75→-0.30) + ank(-0.40→-0.35)")
    print(f"  재생속도: {SLOWDOWN}x 슬로우")
    print("="*72 + "\n")

    step = 0
    while simulation_app.is_running():

        # ── Phase Squat (600~799) — A안 최종 목표: 팔 앞으로 + 쪼그라 앉기 ────────
        if step >= PHASE_SQ_START:
            sq_alpha = min(1.0, (step - PHASE_SQ_START) / PHASE_SQ_RAMP)
            target   = lpt(T2b, T_sq, sq_alpha)
            label    = "PhaseSquat"
            ep_now   = None

        # ── Phase 2b ─────────────────────────────────────────────────────────
        elif step >= PHASE2B_START:
            h = robot.data.root_pos_w[0, 2].item()

            if not p2b_entered:
                p2b_ep_start = (robot.data.joint_pos[0, ep_idx[0]].item()
                                if ep_idx else 0.20)
                p2b_entered  = True
                print(f"\n[Phase 2b 진입] ep_start={p2b_ep_start:.3f}")

            if p2_sp_lock is None and h > P2_H_TRIGGER:
                sp_now     = (robot.data.joint_pos[0, sp_idx[0]].item()
                              if sp_idx else 1.40)
                p2_sp_lock = sp_now
                print(f"\n[{step:5d}] ▶ 어깨 잠금: {p2_sp_lock:.3f}rad ({p2_sp_lock*57.3:.1f}°)")

            b_alpha = min(1.0, (step - PHASE2B_START) / PHASE2B_RAMP)
            ep_now  = lp(p2b_ep_start, 0.0, b_alpha)

            target = T2a.clone()
            for i, name in enumerate(jnames):
                if "hip_pitch" in name or "knee" in name:
                    target[i] = lpt(T2a, T2b, b_alpha)[i]
                elif "ankle_pitch" in name:
                    target[i] = lp(-0.10, -0.40, b_alpha)
                elif "shoulder_pitch" in name:
                    if p2_sp_lock is not None:
                        target[i] = p2_sp_lock
                    else:
                        target[i] = lpt(T2a, T2b, b_alpha)[i]
                elif "shoulder_roll" in name:
                    target[i] = lpt(T2a, T2b, b_alpha)[i]
                elif "elbow_pitch" in name:
                    target[i] = ep_now  # PD target = forced value

            label = "Phase2b■lk" if p2_sp_lock else "Phase2b"

        # ── Phase 2a (150~449) ───────────────────────────────────────────────
        # Phase 0.5에서 발목이 이미 -0.10이므로 별도 발목 램프 불필요
        # hip + arm + elbow 동시 보간 (T05 → T2a)
        elif step >= PHASE2A_START:
            m_alpha = min(1.0, (step - PHASE2A_START) / PHASE2A_RAMP)
            target  = lpt(T05, T2a, m_alpha)
            label   = "Phase2a"
            ep_now  = None

        # ── Phase 0.5 ────────────────────────────────────────────────────────
        else:
            alpha  = min(1.0, step / 150)
            target = lpt(T05i, T05, alpha)
            label  = "Phase0.5"
            ep_now = None

        robot.set_joint_position_target(target.unsqueeze(0))
        unwrapped.scene.write_data_to_sim()
        for _ in range(decimation):
            unwrapped.sim.step()
        unwrapped.scene.update(step_dt)

        # 실제 현실 속도 대비 SLOWDOWN 배 느리게 재생
        time.sleep(step_dt * (SLOWDOWN - 1.0))

        # Phase 2b: 팔꿈치 강제 신전 (PD target과 동일값 → 충돌 없음)
        if step >= PHASE2B_START and ep_idx and p2b_entered and ep_now is not None:
            b_alpha  = min(1.0, (step - PHASE2B_START) / PHASE2B_RAMP)
            ep_vel_v = (-p2b_ep_start / (PHASE2B_RAMP * step_dt)
                        if b_alpha < 1.0 else 0.0)
            ep_pos_t = torch.full((1, len(ep_idx)), ep_now,    device=device)
            ep_vel_t = torch.full((1, len(ep_idx)), ep_vel_v,  device=device)
            robot.write_joint_state_to_sim(ep_pos_t, ep_vel_t,
                                           joint_ids=ep_idx, env_ids=None)

        # ── 출력 ─────────────────────────────────────────────────────────────
        if step % PRINT_INTERVAL == 0:
            jp  = robot.data.joint_pos[0]
            h   = robot.data.root_pos_w[0, 2].item()
            gz  = robot.data.projected_gravity_b[0, 2].item()
            hp  = jp[hip_idx].mean().item()  if hip_idx  else float("nan")
            kn  = jp[knee_idx].mean().item() if knee_idx else float("nan")
            an  = jp[ank_idx].mean().item()  if ank_idx  else float("nan")
            sp  = jp[sp_idx].mean().item()   if sp_idx   else float("nan")
            ep  = jp[ep_idx].mean().item()   if ep_idx   else float("nan")

            try:
                fn = torch.norm(
                    unwrapped.scene.sensors["feet_contact"].data.net_forces_w[0],
                    dim=-1
                )
                lf, rf = fn[0].item(), fn[1].item()
                fstr   = f"발L={lf:.0f}N R={rf:.0f}N {'✓' if lf>5 and rf>5 else '✗발이탈'}"
            except Exception:
                lf, rf = 0.0, 0.0
                fstr   = ""

            if step >= PHASE_SQ_START:
                tgt_hp, tgt_sp, tgt_ep = -1.20, -0.30, 0.30
            elif step >= PHASE2B_START:
                tgt_hp, tgt_sp, tgt_ep = -2.09, 1.75, 0.00
            elif step >= PHASE2A_START:
                tgt_hp, tgt_sp, tgt_ep = -1.40, 1.75, 1.00
            else:
                tgt_hp, tgt_sp, tgt_ep = -0.55, 0.00, 0.20

            body_ang = max(0.0, -gz) * 90.0

            print(f"[{step:5d}|{label:<11}]  h={h:.3f}m ≈{body_ang:.0f}°"
                  f"  hip={hp:+.3f}({tgt_hp:+.2f})"
                  f"  sp={sp:+.3f}({tgt_sp:+.2f})"
                  f"  ep={ep:+.3f}({tgt_ep:+.2f})"
                  f"  kn={kn:+.3f} ank={an:+.3f}  {fstr}")

            if step == PHASE2A_START:
                print("\n" + "-"*60)
                print(f"  >>> Phase 2a 시작: hip+arm+elbow 동시 ({PHASE2A_RAMP}스텝) <<<")
                print(f"  hip(-0.55→-1.40)  sp(0→1.75,100°)  ep(0.20→1.0,57°굽힘)")
                print("-"*60)
                print(f"  [{PHASE_PAUSE_S:.0f}초 일시정지 — 현재 자세 확인하세요]")
                time.sleep(PHASE_PAUSE_S)
                print()
            elif step == PHASE2B_START:
                print("\n" + "-"*60)
                print(f"  >>> Phase 2b 시작: 팔꿈치 신전+발목 재굽힘 ({PHASE2B_RAMP}스텝) <<<")
                print(f"  ep({p2b_ep_start:.2f}→0.00) + ank(-0.10→-0.40) + hip(-1.40→-2.09)")
                print("-"*60)
                print(f"  [{PHASE_PAUSE_S:.0f}초 일시정지 — 현재 자세 확인하세요]")
                time.sleep(PHASE_PAUSE_S)
                print()
            elif step == PHASE2B_END:
                print("\n" + "-"*60)
                if body_ang >= 50.0:
                    print(f"  ✓ 상체 {body_ang:.1f}° 달성 → Phase Squat 진입")
                else:
                    print(f"  △ 상체 {body_ang:.1f}° (낮음) → Phase Squat 시도")
                print(f"  [{PHASE_PAUSE_S:.0f}초 일시정지 — Phase 2b 최종 자세 확인]")
                print("-"*60 + "\n")
                time.sleep(PHASE_PAUSE_S)
            elif step == PHASE_SQ_START:
                print("\n" + "-"*60)
                print(f"  >>> Phase Squat 시작: 팔 앞으로 + 쪼그라 앉기 ({PHASE_SQ_RAMP}스텝) <<<")
                print(f"  [{PHASE_PAUSE_S:.0f}초 일시정지 — 현재 자세 확인하세요]")
                print("-"*60 + "\n")
                time.sleep(PHASE_PAUSE_S)
            elif step == PHASE_SQ_END:
                print("\n" + "="*60)
                fn_ok = (lf > 5 and rf > 5) if 'lf' in dir() else False
                if fn_ok and body_ang >= 30.0:
                    print(f"  ✓ A안 완료: 쪼그라 앉기 달성  각도={body_ang:.1f}°  발접지=L{lf:.0f}N R{rf:.0f}N")
                else:
                    print(f"  △ A안 미달  각도={body_ang:.1f}°")
                print(f"  [5초 일시정지 — 최종 쪼그라 앉기 자세 확인]")
                print("="*60 + "\n")
                time.sleep(5.0)

        step += 1

    env.close()


if __name__ == "__main__":
    main()
