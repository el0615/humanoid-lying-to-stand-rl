"""
test_supine_phase1.py 코드 기반 물리 분석 및 발표 시각화 생성
=============================================================
학습 없는 시뮬레이션에서 설계된 관절 궤적, 추정 토크, 각속도,
정역학/동역학 분석을 도표/그래프로 출력합니다.

실행: python scripts/reinforcement_learning/rsl_rl/analyze_supine_sim.py
결과: presentation_figures/ 폴더에 PNG 저장
"""

import os
import numpy as np
import matplotlib  # noqa: E402 (font setup needs os first)
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm

# 한글 폰트 설정
_kr_font = "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"
if os.path.exists(_kr_font):
    fm.fontManager.addfont(_kr_font)
matplotlib.rcParams["font.family"] = "Noto Sans CJK JP"
matplotlib.rcParams["axes.unicode_minus"] = False
import matplotlib.patches as mpatches
from matplotlib.gridspec import GridSpec
from matplotlib.patches import FancyArrowPatch
import matplotlib.table as tbl

# ───────────────────────────────────────────────────────────────────────────────
# 시뮬레이션 파라미터 (test_supine_phase1.py 와 동일)
# ───────────────────────────────────────────────────────────────────────────────
PHYSICS_DT  = 0.005   # s
DECIMATION  = 4
STEP_DT     = PHYSICS_DT * DECIMATION   # 0.02 s / step

PHASE05_END  = 150
PHASE2A_END  = 450
PHASE2B_END  = 600
PHASE_SQ_END = 800

# 각 phase 기준 각도 (rad)
POSES = {
    "Phase 0.5\n(초기 정착)": {
        "hip_pitch":      -0.55,
        "knee":            1.75,
        "ankle_pitch":    -0.10,
        "shoulder_pitch":  0.00,
        "elbow":           0.20,
    },
    "Phase 2a\n(고관절+팔꿈치 굽힘)": {
        "hip_pitch":      -1.40,
        "knee":            2.20,
        "ankle_pitch":    -0.10,
        "shoulder_pitch":  1.75,
        "elbow":           1.00,
    },
    "Phase 2b\n(팔꿈치 신전+발목)": {
        "hip_pitch":      -2.09,
        "knee":            2.50,
        "ankle_pitch":    -0.40,
        "shoulder_pitch":  1.75,
        "elbow":           0.00,
    },
    "Phase Squat\n(팔 앞+쪼그려)": {
        "hip_pitch":      -1.20,
        "knee":            2.00,
        "ankle_pitch":    -0.35,
        "shoulder_pitch": -0.30,
        "elbow":           0.30,
    },
}

# Actuator 강성 (Nm/rad)
STIFFNESS = {
    "hip_pitch":      200.0,
    "knee":           200.0,
    "ankle_pitch":    150.0,
    "shoulder_pitch": 150.0,
    "elbow":          500.0,
}
DAMPING = {
    "hip_pitch":      5.0,
    "knee":           5.0,
    "ankle_pitch":    2.0,
    "shoulder_pitch": 10.0,
    "elbow":          10.0,
}
EFFORT_LIMIT = {
    "hip_pitch":      200.0,
    "knee":           200.0,
    "ankle_pitch":     40.0,
    "shoulder_pitch": 500.0,
    "elbow":          500.0,
}

JOINT_LABEL = {
    "hip_pitch":      "Hip Pitch",
    "knee":           "Knee",
    "ankle_pitch":    "Ankle Pitch",
    "shoulder_pitch": "Shoulder Pitch",
    "elbow":          "Elbow",
}

COLORS = {
    "hip_pitch":      "#E74C3C",
    "knee":           "#E67E22",
    "ankle_pitch":    "#F1C40F",
    "shoulder_pitch": "#2ECC71",
    "elbow":          "#3498DB",
}

PHASE_COLORS = ["#D5E8D4", "#DAE8FC", "#FFE6CC", "#F8CECC"]
PHASE_NAMES  = ["Phase 0.5\n(초기 정착)", "Phase 2a\n(고관절+팔+팔꿈치)", "Phase 2b\n(팔꿈치 신전+발목)", "Phase Squat\n(팔 앞+쪼그려 앉기)"]
PHASE_STEPS  = [(0, 150), (150, 450), (450, 600), (600, 800)]

os.makedirs("presentation_figures", exist_ok=True)


# ───────────────────────────────────────────────────────────────────────────────
# 궤적 생성 (선형 보간)
# ───────────────────────────────────────────────────────────────────────────────
def build_trajectories():
    total_steps = PHASE_SQ_END
    t = np.arange(total_steps) * STEP_DT
    joints = list(STIFFNESS.keys())
    traj = {j: np.zeros(total_steps) for j in joints}
    pose_list = list(POSES.values())

    for step in range(total_steps):
        if step < PHASE05_END:
            alpha = step / PHASE05_END
            p0 = pose_list[0]
            for j in joints:
                traj[j][step] = p0[j]
        elif step < PHASE2A_END:
            alpha = (step - PHASE05_END) / (PHASE2A_END - PHASE05_END)
            p0, p1 = pose_list[0], pose_list[1]
            for j in joints:
                traj[j][step] = p0[j] * (1 - alpha) + p1[j] * alpha
        elif step < PHASE2B_END:
            alpha = (step - PHASE2A_END) / (PHASE2B_END - PHASE2A_END)
            p0, p1 = pose_list[1], pose_list[2]
            for j in joints:
                traj[j][step] = p0[j] * (1 - alpha) + p1[j] * alpha
        else:
            alpha = (step - PHASE2B_END) / (PHASE_SQ_END - PHASE2B_END)
            p0, p1 = pose_list[2], pose_list[3]
            for j in joints:
                traj[j][step] = p0[j] * (1 - alpha) + p1[j] * alpha
    return t, traj


# ───────────────────────────────────────────────────────────────────────────────
# Figure 1: 관절 각도 궤적 (전체 타임라인)
# ───────────────────────────────────────────────────────────────────────────────
def plot_joint_trajectories(t, traj):
    fig, ax = plt.subplots(figsize=(14, 6))
    fig.patch.set_facecolor("#FAFAFA")
    ax.set_facecolor("#FAFAFA")

    # phase 배경
    for (s0, s1), color, name in zip(PHASE_STEPS, PHASE_COLORS, PHASE_NAMES):
        ax.axvspan(s0 * STEP_DT, s1 * STEP_DT, alpha=0.5, color=color, zorder=0)
        mid = (s0 + s1) / 2 * STEP_DT
        ax.text(mid, 2.95, name, ha="center", va="top", fontsize=9,
                color="#555555", style="italic")

    for j in STIFFNESS:
        ax.plot(t, np.degrees(traj[j]), color=COLORS[j],
                linewidth=2.0, label=JOINT_LABEL[j])

    # phase 경계선
    for s, _ in PHASE_STEPS[1:]:
        ax.axvline(s * STEP_DT, color="#888888", linewidth=1.2, linestyle="--", alpha=0.7)

    ax.set_xlabel("시간 (s)", fontsize=12)
    ax.set_ylabel("관절 각도 (°)", fontsize=12)
    ax.set_title("설계된 관절 각도 궤적 — 학습 없는 시뮬레이션 (test_supine_phase1.py)",
                 fontsize=13, fontweight="bold")
    ax.legend(loc="upper right", fontsize=10, framealpha=0.9)
    ax.grid(True, alpha=0.3)
    ax.set_xlim(0, t[-1])

    # 주요 각도 주석
    annotations = [
        ("Shoulder\n+100°", (5.0, 100), "#2ECC71"),
        ("Elbow\n신전(0°)", (10.0, -5), "#3498DB"),
        ("Hip\n최대굽힘\n-120°", (9.5, -125), "#E74C3C"),
    ]
    for txt, xy, c in annotations:
        ax.annotate(txt, xy=xy, fontsize=8, color=c,
                    bbox=dict(boxstyle="round,pad=0.2", fc="white", ec=c, alpha=0.8))

    plt.tight_layout()
    plt.savefig("presentation_figures/fig1_joint_trajectories.png", dpi=150, bbox_inches="tight")
    plt.close()
    print("✓ fig1_joint_trajectories.png")


# ───────────────────────────────────────────────────────────────────────────────
# Figure 2: 추정 최대 토크 & 각속도 per 페이즈 전환
# ───────────────────────────────────────────────────────────────────────────────
def plot_torque_angvel():
    pose_list = list(POSES.values())
    phase_labels = ["P0.5→2a", "P2a→2b", "P2b→Squat"]
    durations_s  = [
        (PHASE2A_END - PHASE05_END) * STEP_DT,   # 6.0s
        (PHASE2B_END - PHASE2A_END) * STEP_DT,   # 3.0s
        (PHASE_SQ_END - PHASE2B_END) * STEP_DT,  # 4.0s
    ]
    transitions = [(0, 1), (1, 2), (2, 3)]
    joints = list(STIFFNESS.keys())

    torques  = {j: [] for j in joints}
    angvels  = {j: [] for j in joints}

    for (pi, pj), dur in zip(transitions, durations_s):
        for j in joints:
            delta = abs(pose_list[pj][j] - pose_list[pi][j])
            av    = delta / dur                          # rad/s
            tau   = STIFFNESS[j] * delta                # Nm (초기 최대 토크)
            tau   = min(tau, EFFORT_LIMIT[j])
            torques[j].append(tau)
            angvels[j].append(np.degrees(av))

    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    fig.patch.set_facecolor("#FAFAFA")
    fig.suptitle("페이즈 전환별 추정 최대 토크 및 평균 각속도", fontsize=13, fontweight="bold")

    x = np.arange(len(phase_labels))
    width = 0.15

    for ax, data, ylabel, title in [
        (axes[0], torques, "추정 최대 토크 (Nm)", "관절별 추정 최대 토크\n(τ = K × Δθ, effort limit 적용)"),
        (axes[1], angvels, "평균 각속도 (°/s)",   "관절별 평균 각속도\n(ω = Δθ / Δt)"),
    ]:
        ax.set_facecolor("#FAFAFA")
        for k, j in enumerate(joints):
            bars = ax.bar(x + k * width, data[j], width=width,
                          color=COLORS[j], label=JOINT_LABEL[j], alpha=0.85, edgecolor="white")
            for bar in bars:
                h = bar.get_height()
                if h > 0.5:
                    ax.text(bar.get_x() + bar.get_width() / 2, h + 0.5,
                            f"{h:.0f}", ha="center", va="bottom", fontsize=7, color="#333333")

        ax.set_xticks(x + width * 2)
        ax.set_xticklabels(phase_labels, fontsize=11)
        ax.set_ylabel(ylabel, fontsize=11)
        ax.set_title(title, fontsize=11)
        ax.legend(fontsize=9, loc="upper right", framealpha=0.9)
        ax.grid(True, axis="y", alpha=0.3)
        ax.set_facecolor("#FAFAFA")

    # effort limit 주석
    axes[0].axhline(200, color="#E74C3C", linewidth=1.0, linestyle=":", alpha=0.6)
    axes[0].text(2.6, 202, "leg effort limit (200Nm)", fontsize=8, color="#E74C3C")
    axes[0].axhline(500, color="#3498DB", linewidth=1.0, linestyle=":", alpha=0.6)
    axes[0].text(2.6, 502, "arm effort limit (500Nm)", fontsize=8, color="#3498DB")

    plt.tight_layout()
    plt.savefig("presentation_figures/fig2_torque_angvel.png", dpi=150, bbox_inches="tight")
    plt.close()
    print("✓ fig2_torque_angvel.png")


# ───────────────────────────────────────────────────────────────────────────────
# Figure 3: 관절 각도 변위 누적 (총 이동량)
# ───────────────────────────────────────────────────────────────────────────────
def plot_displacement(t, traj):
    fig, axes = plt.subplots(2, 3, figsize=(14, 7))
    fig.patch.set_facecolor("#FAFAFA")
    fig.suptitle("관절별 각도 변위 — 전체 구간", fontsize=13, fontweight="bold")

    joints = list(STIFFNESS.keys())
    axes_flat = axes.flatten()

    for idx, j in enumerate(joints):
        ax = axes_flat[idx]
        ax.set_facecolor("#FAFAFA")
        angle_deg = np.degrees(traj[j])
        vel_deg_s = np.gradient(angle_deg, STEP_DT)

        color = COLORS[j]
        ax2 = ax.twinx()

        # phase 배경
        for (s0, s1), pc in zip(PHASE_STEPS, PHASE_COLORS):
            ax.axvspan(s0 * STEP_DT, s1 * STEP_DT, alpha=0.4, color=pc, zorder=0)

        ax.plot(t, angle_deg, color=color, linewidth=2.0, label="각도 (°)")
        ax2.plot(t, vel_deg_s, color=color, linewidth=1.2, linestyle="--",
                 alpha=0.6, label="각속도 (°/s)")

        ax.set_title(JOINT_LABEL[j], fontsize=11, fontweight="bold")
        ax.set_xlabel("시간 (s)", fontsize=9)
        ax.set_ylabel("각도 (°)", fontsize=9, color=color)
        ax2.set_ylabel("각속도 (°/s)", fontsize=8, color=color, alpha=0.7)
        ax.tick_params(axis="y", labelcolor=color)
        ax2.tick_params(axis="y", labelcolor=color, labelsize=7)
        ax.grid(True, alpha=0.25)

        total_disp = np.sum(np.abs(np.diff(angle_deg)))
        ax.text(0.05, 0.95, f"총변위: {total_disp:.1f}°", transform=ax.transAxes,
                fontsize=8, va="top",
                bbox=dict(boxstyle="round,pad=0.2", fc="white", ec=color, alpha=0.8))

    # 마지막 서브플롯은 범례용
    ax_leg = axes_flat[5]
    ax_leg.axis("off")
    legend_elements = [
        mpatches.Patch(color=c, label=JOINT_LABEL[j], alpha=0.85)
        for j, c in COLORS.items()
    ]
    ax_leg.legend(handles=legend_elements, loc="center", fontsize=11,
                  title="관절 범례", title_fontsize=11, framealpha=0.9)
    ax_leg.text(0.5, 0.15, "실선: 각도 (°)\n점선: 각속도 (°/s)",
                ha="center", transform=ax_leg.transAxes, fontsize=10, color="#555555")

    plt.tight_layout()
    plt.savefig("presentation_figures/fig3_displacement_velocity.png", dpi=150, bbox_inches="tight")
    plt.close()
    print("✓ fig3_displacement_velocity.png")


# ───────────────────────────────────────────────────────────────────────────────
# Figure 4: 물리 파라미터 테이블 (Actuator 설계 근거)
# ───────────────────────────────────────────────────────────────────────────────
def plot_parameter_table():
    fig, ax = plt.subplots(figsize=(12, 5))
    fig.patch.set_facecolor("#FAFAFA")
    ax.axis("off")
    ax.set_title("학습 없는 시뮬레이션 — Actuator 물리 파라미터 설계",
                 fontsize=13, fontweight="bold", pad=20)

    col_labels = ["관절", "강성 K\n(Nm/rad)", "감쇠 B\n(Ns/rad)", "출력 한계\n(Nm)",
                  "주요 역할", "설계 근거"]
    rows = [
        ["Hip Pitch",      "200",  "5",  "200", "체중 지지 (하체)",   "대퇴 4두근 상당\n최대 굴곡 -120° 지지"],
        ["Knee",           "200",  "5",  "200", "무릎 굽힘·신전",     "무릎 굴곡 2.8rad\n지면 반력 수용"],
        ["Ankle Pitch",    "150",  "2",   "40", "발목 배굴·저굴",     "발바닥 밀착 유지\nstiffness 20→40 조정"],
        ["Shoulder Pitch", "150", "10",  "500", "상체 들기\n(팔 지지)", "팔 1.75rad(100°) 후방\n어깨 잠금 로직 적용"],
        ["Elbow",          "500", "10",  "500", "팔꿈치 굽힘→신전",   "신전 시 지면 밀기\nstiffness 500 강화 적용"],
    ]

    table = ax.table(
        cellText=rows,
        colLabels=col_labels,
        loc="center",
        cellLoc="center",
    )
    table.auto_set_font_size(False)
    table.set_fontsize(10)
    table.scale(1.3, 2.2)

    header_color = "#2C3E50"
    row_colors   = ["#EBF5FB", "#FDFEFE"]
    for (r, c), cell in table.get_celld().items():
        if r == 0:
            cell.set_facecolor(header_color)
            cell.set_text_props(color="white", fontweight="bold")
        else:
            cell.set_facecolor(row_colors[r % 2])
        cell.set_edgecolor("#CCCCCC")

    plt.tight_layout()
    plt.savefig("presentation_figures/fig4_parameter_table.png", dpi=150, bbox_inches="tight")
    plt.close()
    print("✓ fig4_parameter_table.png")


# ───────────────────────────────────────────────────────────────────────────────
# Figure 5: 페이즈 타임라인 + 정역학/동역학 설계 흐름
# ───────────────────────────────────────────────────────────────────────────────
def plot_phase_timeline():
    fig, ax = plt.subplots(figsize=(14, 5))
    fig.patch.set_facecolor("#FAFAFA")
    ax.set_facecolor("#FAFAFA")
    ax.set_xlim(0, PHASE_SQ_END * STEP_DT)
    ax.set_ylim(0, 1)
    ax.axis("off")
    ax.set_title("페이즈 타임라인 및 물리적 설계 근거", fontsize=13, fontweight="bold")

    phase_info = [
        (PHASE_STEPS[0], PHASE_COLORS[0], "Phase 0.5\n(0 ~ 3.0s)",
         "초기 정착\n─────────────────\n• 발바닥 전면 접촉 확보\n• shoulder_roll 15°→40° 벌림\n• 정역학: 팔 접지면 확보\n  → CoM 지지기저 확보"),
        (PHASE_STEPS[1], PHASE_COLORS[1], "Phase 2a\n(3.0 ~ 9.0s)",
         "고관절+팔+팔꿈치 굽힘\n─────────────────\n• hip -31°→-80° (6초)\n• shoulder 0°→100° 후방\n• elbow 11°→57° 굽힘\n• 동역학: 속도 0.29rad/s\n  토크 ≈ 200Nm (leg)\n       ≈ 150Nm (shoulder)"),
        (PHASE_STEPS[2], PHASE_COLORS[2], "Phase 2b\n(9.0 ~ 12.0s)",
         "팔꿈치 신전 + 발목 재굽힘\n─────────────────\n• elbow 57°→0° 신전 (지면 밀기)\n• hip -80°→-120° (3초)\n• ankle -6°→-23° 재굽힘\n• 정역학: 팔꿈치 stiff=500Nm/rad\n  → 지면 반력 이용 상체 들기"),
        (PHASE_STEPS[3], PHASE_COLORS[3], "Phase Squat\n(12.0 ~ 16.0s)",
         "팔 앞으로 + 쪼그려 앉기\n─────────────────\n• shoulder 100°→-17° (앞으로)\n• hip -120°→-69° 완화\n• ankle -23°→-20° 유지\n• 동역학: 관성 활용 균형 이동\n  → 기립 준비 자세"),
    ]

    for (s0, s1), color, title, desc in phase_info:
        t0, t1 = s0 * STEP_DT, s1 * STEP_DT
        rect = mpatches.FancyBboxPatch(
            (t0 + 0.05, 0.55), (t1 - t0 - 0.1), 0.38,
            boxstyle="round,pad=0.05", linewidth=1.5,
            edgecolor="#888888", facecolor=color, zorder=2
        )
        ax.add_patch(rect)
        ax.text((t0 + t1) / 2, 0.74, title,
                ha="center", va="center", fontsize=9, fontweight="bold", color="#333333")

        desc_box = mpatches.FancyBboxPatch(
            (t0 + 0.05, 0.04), (t1 - t0 - 0.1), 0.44,
            boxstyle="round,pad=0.05", linewidth=1.0,
            edgecolor="#AAAAAA", facecolor="white", zorder=2, alpha=0.9
        )
        ax.add_patch(desc_box)
        ax.text((t0 + t1) / 2, 0.265, desc,
                ha="center", va="center", fontsize=7.5, color="#333333",
                linespacing=1.4)

    # 시간 축
    for s, _ in PHASE_STEPS[1:]:
        ax.axvline(s * STEP_DT, color="#888888", linewidth=1.5, linestyle="--", alpha=0.5, ymin=0, ymax=1)

    for t_mark in np.arange(0, PHASE_SQ_END * STEP_DT + 0.1, 2.0):
        ax.text(t_mark, -0.03, f"{t_mark:.0f}s",
                ha="center", va="top", fontsize=8, color="#555555")
    ax.text(PHASE_SQ_END * STEP_DT / 2, -0.09, "시간 (s)",
            ha="center", fontsize=10, color="#333333")

    plt.tight_layout()
    plt.savefig("presentation_figures/fig5_phase_timeline.png", dpi=150, bbox_inches="tight")
    plt.close()
    print("✓ fig5_phase_timeline.png")


# ───────────────────────────────────────────────────────────────────────────────
# Figure 6: 각 페이즈 자세 요약 (관절 각도 레이더 차트)
# ───────────────────────────────────────────────────────────────────────────────
def plot_radar():
    categories = ["Hip\nPitch", "Knee", "Ankle\nPitch", "Shoulder\nPitch", "Elbow"]
    N = len(categories)
    angles = np.linspace(0, 2 * np.pi, N, endpoint=False).tolist()
    angles += angles[:1]

    pose_keys = list(POSES.keys())
    pose_vals = [
        [abs(v) for v in POSES[k].values()]
        for k in pose_keys
    ]

    # normalize to [0, 1] per joint
    maxvals = [max(abs(POSES[k][j]) for k in pose_keys) for j in STIFFNESS]
    maxvals = [max(v, 0.01) for v in maxvals]

    fig, axes = plt.subplots(2, 2, figsize=(12, 10),
                             subplot_kw=dict(polar=True))
    fig.patch.set_facecolor("#FAFAFA")
    fig.suptitle("페이즈별 관절 각도 분포 (Radar Chart)\n각도 절댓값 기준 (클수록 큰 굴곡)", fontsize=13, fontweight="bold")

    radar_colors = ["#27AE60", "#2980B9", "#E67E22", "#E74C3C"]

    for ax, vals_raw, pk, color in zip(axes.flatten(), pose_vals, pose_keys, radar_colors):
        vals_norm = [v / m for v, m in zip(vals_raw, maxvals)]
        vals_norm += vals_norm[:1]

        ax.set_facecolor("#FAFAFA")
        ax.plot(angles, vals_norm, color=color, linewidth=2)
        ax.fill(angles, vals_norm, color=color, alpha=0.25)
        ax.set_thetagrids(np.degrees(angles[:-1]), categories, fontsize=10)
        ax.set_ylim(0, 1)
        ax.set_yticks([0.25, 0.5, 0.75, 1.0])
        ax.set_yticklabels(["25%", "50%", "75%", "100%"], fontsize=7)
        ax.set_title(pk, fontsize=10, fontweight="bold", pad=15, color=color)
        ax.grid(True, alpha=0.3)

        # 실제 각도 값 표시
        for angle, val_raw, cat in zip(angles[:-1], vals_raw, categories):
            ax.text(angle, 1.15, f"{np.degrees(val_raw):.0f}°",
                    ha="center", va="center", fontsize=8, color=color,
                    bbox=dict(boxstyle="round,pad=0.1", fc="white", ec=color, alpha=0.7))

    plt.tight_layout()
    plt.savefig("presentation_figures/fig6_radar_poses.png", dpi=150, bbox_inches="tight")
    plt.close()
    print("✓ fig6_radar_poses.png")


# ───────────────────────────────────────────────────────────────────────────────
# Figure 7: 에너지 추정 (W = τ × Δθ 근사)
# ───────────────────────────────────────────────────────────────────────────────
def plot_energy():
    pose_list = list(POSES.values())
    transitions = [
        ("P0.5→2a", 0, 1, (PHASE2A_END - PHASE05_END) * STEP_DT),
        ("P2a→2b",  1, 2, (PHASE2B_END - PHASE2A_END) * STEP_DT),
        ("P2b→Squat", 2, 3, (PHASE_SQ_END - PHASE2B_END) * STEP_DT),
    ]
    joints = list(STIFFNESS.keys())

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    fig.patch.set_facecolor("#FAFAFA")
    fig.suptitle("관절별 추정 역학적 에너지 (W ≈ ½ · K · Δθ²)", fontsize=13, fontweight="bold")

    energies = {j: [] for j in joints}
    powers   = {j: [] for j in joints}
    labels   = []

    for name, pi, pj, dur in transitions:
        labels.append(name)
        for j in joints:
            delta = abs(pose_list[pj][j] - pose_list[pi][j])
            E = 0.5 * STIFFNESS[j] * delta ** 2   # J (스프링 에너지 근사)
            P = E / dur                             # W
            energies[j].append(E)
            powers[j].append(P)

    x = np.arange(len(labels))
    width = 0.15

    for ax, data, ylabel, title in [
        (axes[0], energies, "추정 에너지 (J)",   "페이즈 전환 추정 에너지\n(E ≈ ½·K·Δθ²)"),
        (axes[1], powers,   "추정 평균 출력 (W)", "페이즈 전환 추정 평균 출력\n(P = E / Δt)"),
    ]:
        ax.set_facecolor("#FAFAFA")
        for k, j in enumerate(joints):
            bars = ax.bar(x + k * width, data[j], width=width,
                          color=COLORS[j], label=JOINT_LABEL[j], alpha=0.85, edgecolor="white")
            for bar in bars:
                h = bar.get_height()
                if h > 0.5:
                    ax.text(bar.get_x() + bar.get_width() / 2, h + 0.5,
                            f"{h:.0f}", ha="center", va="bottom", fontsize=7)
        ax.set_xticks(x + width * 2)
        ax.set_xticklabels(labels, fontsize=11)
        ax.set_ylabel(ylabel, fontsize=11)
        ax.set_title(title, fontsize=11)
        ax.legend(fontsize=9, loc="upper right", framealpha=0.9)
        ax.grid(True, axis="y", alpha=0.3)

    plt.tight_layout()
    plt.savefig("presentation_figures/fig7_energy_power.png", dpi=150, bbox_inches="tight")
    plt.close()
    print("✓ fig7_energy_power.png")


# ───────────────────────────────────────────────────────────────────────────────
# Main
# ───────────────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    print("=== 시뮬레이션 물리 분석 시각화 생성 중 ===\n")
    t, traj = build_trajectories()

    plot_joint_trajectories(t, traj)
    plot_torque_angvel()
    plot_displacement(t, traj)
    plot_parameter_table()
    plot_phase_timeline()
    plot_radar()
    plot_energy()

    print("\n=== 완료 ===")
    print("저장 위치: presentation_figures/")
    print("  fig1_joint_trajectories.png  — 관절 각도 궤적 (전체 타임라인)")
    print("  fig2_torque_angvel.png       — 추정 최대 토크 & 평균 각속도")
    print("  fig3_displacement_velocity.png — 관절별 변위·각속도 상세")
    print("  fig4_parameter_table.png     — Actuator 물리 파라미터 테이블")
    print("  fig5_phase_timeline.png      — 페이즈 타임라인 + 물리 설계 근거")
    print("  fig6_radar_poses.png         — 페이즈별 관절 각도 레이더 차트")
    print("  fig7_energy_power.png        — 추정 에너지·출력")
