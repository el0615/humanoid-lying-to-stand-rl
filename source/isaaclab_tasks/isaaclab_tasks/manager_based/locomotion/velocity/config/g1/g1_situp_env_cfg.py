"""
G1 Phase 2 (Situp) 독립 학습 환경
=====================================
Phase 0.5 완료 상태(팔 벌린 채 누운 자세)에서 시작,
Phase 2a → Phase 2b 동작만 집중 학습.

Phase 2a: 팔 뒤로 100°(sp=1.75) + 팔꿈치 57° 굽힘(ep=1.0) + 발목 flat(-0.10)
Phase 2b: 팔꿈치 신전(ep→0.0, 손 지면 밀기) + 발목 재굽힘(ank→-0.40) → 상체 60~70°

학습: ./isaaclab.sh -p scripts/reinforcement_learning/rsl_rl/train.py
        --task Isaac-G1-Situp-v0 --headless --run_name g1_situp_v1
플레이: ./isaaclab.sh -p scripts/reinforcement_learning/rsl_rl/play.py
        --task Isaac-G1-Situp-v0 --num_envs 4 --checkpoint <path>
"""

import torch
import isaaclab.sim as sim_utils
from isaaclab.managers import (
    RewardTermCfg as RewTerm,
    SceneEntityCfg,
    TerminationTermCfg as TermTerm,
)
from isaaclab.sensors import ContactSensorCfg
from isaaclab.utils import configclass
import isaaclab_tasks.manager_based.locomotion.velocity.mdp as mdp
from isaaclab_tasks.manager_based.locomotion.velocity.config.g1.rough_env_cfg import G1RoughEnvCfg
from isaaclab_tasks.manager_based.locomotion.velocity.velocity_env_cfg import LocomotionVelocityRoughEnvCfg
from isaaclab_assets import G1_CFG  # isort: skip


# ─────────────────────────────────────────────────────────────────────────────
# 보상 함수 (Phase 2 전용, 간결하게)
# ─────────────────────────────────────────────────────────────────────────────

def reward_arm_sweep(env) -> torch.Tensor:
    """shoulder_pitch → 1.75(100°) 선형 보상. sp=0→r=0, sp=1.75→r=1."""
    asset  = env.scene["robot"]
    jpos   = asset.data.joint_pos
    sp_idx = [i for i, n in enumerate(asset.joint_names) if "shoulder_pitch" in n]
    if not sp_idx:
        return torch.zeros(env.num_envs, device=env.device)
    sp = jpos[:, sp_idx].mean(dim=1)
    return torch.clamp(sp / 1.75, 0.0, 1.0)


def reward_elbow_bend_2a(env) -> torch.Tensor:
    """Phase 2a (sp < 1.75): 팔꿈치 ep → 1.0(57°굽힘) 보상."""
    asset  = env.scene["robot"]
    jpos   = asset.data.joint_pos
    sp_idx = [i for i, n in enumerate(asset.joint_names) if "shoulder_pitch" in n]
    ep_idx = [i for i, n in enumerate(asset.joint_names) if "elbow_pitch"    in n]
    result = torch.zeros(env.num_envs, device=env.device)
    if not sp_idx or not ep_idx:
        return result
    sp   = jpos[:, sp_idx].mean(dim=1)
    ep   = jpos[:, ep_idx].mean(dim=1)
    mask = (sp < 1.75)
    if not mask.any():
        return result
    result[mask] = torch.exp(-torch.square(ep[mask] - 1.00) * 4.0)
    return result


def reward_elbow_extend_2b(env) -> torch.Tensor:
    """Phase 2b (sp >= 1.75): 팔꿈치 ep → 0.0(신전, 손 지면 밀기) 보상."""
    asset  = env.scene["robot"]
    jpos   = asset.data.joint_pos
    sp_idx = [i for i, n in enumerate(asset.joint_names) if "shoulder_pitch" in n]
    ep_idx = [i for i, n in enumerate(asset.joint_names) if "elbow_pitch"    in n]
    result = torch.zeros(env.num_envs, device=env.device)
    if not sp_idx or not ep_idx:
        return result
    sp   = jpos[:, sp_idx].mean(dim=1)
    ep   = jpos[:, ep_idx].mean(dim=1)
    mask = (sp >= 1.75)
    if not mask.any():
        return result
    result[mask] = torch.exp(-torch.square(ep[mask]) * 8.0)
    return result


def reward_body_rise(env) -> torch.Tensor:
    """상체가 지면과 이루는 각도가 클수록 보상. 60°(gz=-0.87) 이상 시 최대."""
    asset  = env.scene["robot"]
    gz_b   = asset.data.projected_gravity_b[:, 2]
    # gz=-1.0: 완전 직립(90°), gz=0.0: 누운 상태(0°)
    # clamp: 0°(0.0) → 60°(-0.87) 구간 선형
    return torch.clamp(-gz_b, 0.0, 1.0)


def reward_foot_traction(env) -> torch.Tensor:
    """양 발바닥 접지력 클수록 보상 — 발이 지면을 밀어 팔 부담 분산."""
    try:
        fn    = torch.norm(env.scene.sensors["feet_contact"].data.net_forces_w, dim=-1)
        total = fn[:, 0] + fn[:, 1]
        return torch.clamp(total / 500.0, 0.0, 1.0)
    except Exception:
        return torch.zeros(env.num_envs, device=env.device)


def reward_ankle_flat_2a(env) -> torch.Tensor:
    """Phase 2a (sp < 1.75): 발목 ankle_pitch → -0.10(발바닥 전면 밀착) 보상."""
    asset   = env.scene["robot"]
    jpos    = asset.data.joint_pos
    sp_idx  = [i for i, n in enumerate(asset.joint_names) if "shoulder_pitch" in n]
    ank_idx = [i for i, n in enumerate(asset.joint_names) if "ankle_pitch"    in n]
    result  = torch.zeros(env.num_envs, device=env.device)
    if not sp_idx or not ank_idx:
        return result
    sp   = jpos[:, sp_idx].mean(dim=1)
    ank  = jpos[:, ank_idx].mean(dim=1)
    mask = (sp < 1.75)
    if not mask.any():
        return result
    result[mask] = torch.exp(-torch.square(ank[mask] - (-0.10)) * 20.0)
    return result


def reward_ankle_flex_2b(env) -> torch.Tensor:
    """Phase 2b (sp >= 1.75): 발목 ankle_pitch → -0.40(재굽힘) 보상."""
    asset   = env.scene["robot"]
    jpos    = asset.data.joint_pos
    sp_idx  = [i for i, n in enumerate(asset.joint_names) if "shoulder_pitch" in n]
    ank_idx = [i for i, n in enumerate(asset.joint_names) if "ankle_pitch"    in n]
    result  = torch.zeros(env.num_envs, device=env.device)
    if not sp_idx or not ank_idx:
        return result
    sp   = jpos[:, sp_idx].mean(dim=1)
    ank  = jpos[:, ank_idx].mean(dim=1)
    mask = (sp >= 1.75)
    if not mask.any():
        return result
    result[mask] = torch.exp(-torch.square(ank[mask] - (-0.40)) * 10.0)
    return result


def penalty_arm_overload(env) -> torch.Tensor:
    """팔꿈치·어깨 토크 과부하 패널티 (50Nm 초과분)."""
    asset   = env.scene["robot"]
    torques = asset.data.applied_torque
    sp_idx  = [i for i, n in enumerate(asset.joint_names) if "shoulder_pitch" in n]
    ep_idx  = [i for i, n in enumerate(asset.joint_names) if "elbow_pitch"    in n]
    if not sp_idx or not ep_idx:
        return torch.zeros(env.num_envs, device=env.device)
    arm_torque = torques[:, sp_idx + ep_idx].abs().mean(dim=1)
    return torch.clamp(arm_torque - 50.0, min=0.0)


def penalty_body_backward(env) -> torch.Tensor:
    """상체가 뒤로 기울어져 쓰러지는 것 방지. gz > 0.5(약 30° 뒤로) 이상 패널티."""
    asset = env.scene["robot"]
    gz_b  = asset.data.projected_gravity_b[:, 2]
    return torch.clamp(gz_b - 0.5, min=0.0).pow(2)


def penalty_forward_fall(env) -> torch.Tensor:
    """앞으로 넘어지는 것 방지. gz < -0.95(약 72° 이상 앞쏠림) 패널티.
    쪼그라 앉은 자세(30~60°)를 넘어 앞으로 쓰러지면 강하게 억제.
    """
    asset = env.scene["robot"]
    gz_b  = asset.data.projected_gravity_b[:, 2]
    return torch.clamp(-gz_b - 0.95, min=0.0).pow(2)


def reward_stable_squat(env) -> torch.Tensor:
    """A안 핵심 보상: 양 발바닥 밀착 + 앞으로 안 넘어지는 쪼그라 앉기 달성.

    조건 (동시 만족 시 큰 보상):
    1. 상체 30~65° (gz 범위 -0.57 ~ -0.82)
    2. 양 발 접지력 > 50N
    3. 고관절 굽힘 (-0.8 ~ -1.6)
    4. 낮은 각속도 (안정성)
    """
    asset   = env.scene["robot"]
    gz_b    = asset.data.projected_gravity_b[:, 2]
    jpos    = asset.data.joint_pos
    ang_vel = asset.data.root_ang_vel_b

    # 상체 각도 30~65° 범위
    angle_ok = (gz_b > -0.82) & (gz_b < -0.50)

    # 양 발 접지력
    try:
        fn       = torch.norm(env.scene.sensors["feet_contact"].data.net_forces_w, dim=-1)
        feet_ok  = (fn[:, 0] > 50.0) & (fn[:, 1] > 50.0)
    except Exception:
        feet_ok  = torch.ones(env.num_envs, dtype=torch.bool, device=env.device)

    # 고관절 굽힘
    hip_idx  = [i for i, n in enumerate(asset.joint_names) if "hip_pitch" in n]
    hip_ok   = torch.ones(env.num_envs, dtype=torch.bool, device=env.device)
    if hip_idx:
        hip_mean = jpos[:, hip_idx].mean(dim=1)
        hip_ok   = (hip_mean < -0.8) & (hip_mean > -1.8)

    # 안정성 (각속도 작을수록 좋음)
    stability = torch.exp(-ang_vel.norm(dim=1) * 2.0)

    mask   = angle_ok & feet_ok & hip_ok
    result = torch.zeros(env.num_envs, device=env.device)
    result[mask] = stability[mask]
    return result


def penalty_elbow_hyperext(env) -> torch.Tensor:
    """팔꿈치 역방향 꺾임(ep < 0.05) 강력 차단."""
    asset  = env.scene["robot"]
    jpos   = asset.data.joint_pos
    ep_idx = [i for i, n in enumerate(asset.joint_names) if "elbow_pitch" in n]
    if not ep_idx:
        return torch.zeros(env.num_envs, device=env.device)
    ep = jpos[:, ep_idx].mean(dim=1)
    return torch.clamp(0.05 - ep, min=0.0).pow(2)


def penalty_elbow_overbend(env) -> torch.Tensor:
    """팔꿈치 과도 굽힘(ep > 1.5) 차단 — ep=1.0이 목표이므로 1.5 이상만 억제."""
    asset  = env.scene["robot"]
    jpos   = asset.data.joint_pos
    ep_idx = [i for i, n in enumerate(asset.joint_names) if "elbow_pitch" in n]
    if not ep_idx:
        return torch.zeros(env.num_envs, device=env.device)
    ep = jpos[:, ep_idx].mean(dim=1)
    return torch.clamp(ep - 1.5, min=0.0).pow(2)


def penalty_sp_forward(env) -> torch.Tensor:
    """shoulder_pitch < 0 (팔 앞으로) 차단."""
    asset  = env.scene["robot"]
    jpos   = asset.data.joint_pos
    sp_idx = [i for i, n in enumerate(asset.joint_names) if "shoulder_pitch" in n]
    if not sp_idx:
        return torch.zeros(env.num_envs, device=env.device)
    sp = jpos[:, sp_idx].mean(dim=1)
    return torch.clamp(-sp, min=0.0).pow(2)


def penalty_ankle_positive(env) -> torch.Tensor:
    """ankle_pitch > 0 (발뒤꿈치만 닿는 자세) 차단."""
    asset   = env.scene["robot"]
    jpos    = asset.data.joint_pos
    ank_idx = [i for i, n in enumerate(asset.joint_names) if "ankle_pitch" in n]
    if not ank_idx:
        return torch.zeros(env.num_envs, device=env.device)
    ank = jpos[:, ank_idx].mean(dim=1)
    return torch.clamp(ank, min=0.0).pow(2) * 5.0


def penalty_asymmetry(env) -> torch.Tensor:
    """좌우 비대칭 억제 (shoulder_pitch / elbow_pitch 차이)."""
    asset  = env.scene["robot"]
    jpos   = asset.data.joint_pos
    jnames = asset.joint_names
    nidx   = {n: i for i, n in enumerate(jnames)}
    pen    = torch.zeros(env.num_envs, device=env.device)
    for lkey, rkey in [
        ("left_shoulder_pitch_joint",  "right_shoulder_pitch_joint"),
        ("left_elbow_pitch_joint",     "right_elbow_pitch_joint"),
        ("left_shoulder_roll_joint",   "right_shoulder_roll_joint"),
    ]:
        if lkey in nidx and rkey in nidx:
            diff = jpos[:, nidx[lkey]] - jpos[:, nidx[rkey]]
            pen  = pen + torch.square(diff)
    return pen


def penalty_elbow_roll(env) -> torch.Tensor:
    """elbow_roll 비틀기 억제."""
    asset  = env.scene["robot"]
    jpos   = asset.data.joint_pos
    er_idx = [i for i, n in enumerate(asset.joint_names) if "elbow_roll" in n]
    if not er_idx:
        return torch.zeros(env.num_envs, device=env.device)
    er = torch.abs(jpos[:, er_idx]).mean(dim=1)
    return torch.clamp(er - 0.05, min=0.0).pow(2)


def termination_situp(env, asset_cfg: SceneEntityCfg) -> torch.Tensor:
    """종료 조건:
    - 몸이 너무 심하게 뒤로 쓰러짐 (gz > 0.85)
    - 몸이 지면에 완전히 붙음 (height < 0.05)
    """
    asset  = env.scene[asset_cfg.name]
    height = asset.data.root_pos_w[:, 2]
    gz_b   = asset.data.projected_gravity_b[:, 2]
    done   = (gz_b > 0.85) | (height < 0.05)
    return done


# ─────────────────────────────────────────────────────────────────────────────
# 환경 설정
# ─────────────────────────────────────────────────────────────────────────────

@configclass
class G1SitupRewardsCfg:
    """Phase 2 전용 보상 (간결)."""
    # 기본 정규화 보상
    dof_torques_l2 = RewTerm(func=mdp.joint_torques_l2, weight=-1.0e-5)
    dof_acc_l2     = RewTerm(func=mdp.joint_acc_l2,     weight=-1.0e-7)
    action_rate_l2 = RewTerm(func=mdp.action_rate_l2,   weight=-0.02)

    # Phase 2 핵심 보상
    arm_sweep:        RewTerm | None = None
    elbow_bend_2a:    RewTerm | None = None
    elbow_extend_2b:  RewTerm | None = None
    body_rise:        RewTerm | None = None
    foot_traction:    RewTerm | None = None
    ankle_flat_2a:    RewTerm | None = None
    ankle_flex_2b:    RewTerm | None = None

    # A안 핵심 목표
    stable_squat:       RewTerm | None = None  # 양 발바닥 밀착 + 안정적 쪼그라 앉기

    # 패널티
    arm_overload_pen:   RewTerm | None = None
    body_backward_pen:  RewTerm | None = None
    forward_fall_pen:   RewTerm | None = None  # 앞으로 넘어짐 방지
    elbow_hyperext_pen: RewTerm | None = None
    elbow_overbend_pen: RewTerm | None = None
    sp_forward_pen:     RewTerm | None = None
    ankle_positive_pen: RewTerm | None = None
    asymmetry_pen:      RewTerm | None = None
    elbow_roll_pen:     RewTerm | None = None


@configclass
class G1SitupEnvCfg(G1RoughEnvCfg):
    """G1 Phase 2 Situp 독립 학습 환경."""

    rewards: G1SitupRewardsCfg = G1SitupRewardsCfg()  # type: ignore[assignment]

    def __post_init__(self):
        # G1RoughEnvCfg.__post_init__은 G1SitupRewardsCfg에 없는 reward 필드를
        # 직접 수정하므로 건너뛰고, 조부모를 직접 호출한 뒤 G1 로봇만 수동 설정.
        LocomotionVelocityRoughEnvCfg.__post_init__(self)

        # ── G1 로봇 설정 (G1RoughEnvCfg에서 가져옴) ───────────────────────────
        self.scene.robot = G1_CFG.replace(prim_path="{ENV_REGEX_NS}/Robot")
        self.events.push_robot = None  # type: ignore[assignment]
        self.events.add_base_mass = None  # type: ignore[assignment]
        self.events.base_com = None  # type: ignore[assignment]
        if self.events.base_external_force_torque is not None:
            self.events.base_external_force_torque.params["asset_cfg"].body_names = ["torso_link"]

        # ── 지형 ──────────────────────────────────────────────────────────────
        self.scene.terrain.terrain_type      = "plane"
        self.scene.terrain.terrain_generator = None
        if hasattr(self.curriculum, "terrain_levels"):
            self.curriculum.terrain_levels = None  # type: ignore[assignment]
        if hasattr(self.scene, "height_scanner"):
            self.scene.height_scanner = None  # type: ignore[assignment]
        if hasattr(self.observations.policy, "height_scan"):
            self.observations.policy.height_scan = None  # type: ignore[assignment]

        self.scene.terrain.physics_material = sim_utils.RigidBodyMaterialCfg(
            static_friction=1.0, dynamic_friction=1.0, restitution=0.0,
            friction_combine_mode="multiply", restitution_combine_mode="multiply",
        )

        # ── 접촉 센서 ─────────────────────────────────────────────────────────
        self.scene.feet_contact = ContactSensorCfg(  # type: ignore[attr-defined]
            prim_path="{ENV_REGEX_NS}/Robot/.*_ankle_roll_link",
            history_length=1,
            track_air_time=False,
        )

        # ── PhysX ─────────────────────────────────────────────────────────────
        self.sim.physx.gpu_max_rigid_contact_count = 2**23
        self.sim.physx.gpu_max_rigid_patch_count   = 2**22

        # ── 명령 비활성화 ──────────────────────────────────────────────────────
        self.commands.base_velocity = None  # type: ignore[assignment]
        if hasattr(self.observations.policy, "velocity_commands"):
            self.observations.policy.velocity_commands = None  # type: ignore[assignment]

        # ── 에피소드 ──────────────────────────────────────────────────────────
        self.episode_length_s = 15.0  # 15초: Phase 2a(5s) + Phase 2b(5s) + 유지(5s)

        # ── 초기 자세: Phase 0.5 완료 상태 (팔 벌린 채 누운 자세) ──────────────
        self.scene.robot.init_state.pos = (0.0, 0.0, 0.12)
        self.scene.robot.init_state.rot = (0.707, 0.0, -0.707, 0.0)  # 등 대고 누운 자세
        self.scene.robot.init_state.joint_pos = {
            ".*_hip_pitch_joint":      -0.55,  # Phase 0.5 완료 자세
            ".*_knee_joint":            1.75,
            ".*_hip_roll_joint":        0.0,
            ".*_hip_yaw_joint":         0.0,
            ".*_ankle_pitch_joint":    -0.10,  # 발바닥 전면 밀착 상태
            ".*_ankle_roll_joint":      0.0,
            "torso_joint":              0.0,
            ".*_shoulder_pitch_joint":  0.00,  # 팔 아직 뒤로 안 돌린 상태
            ".*_shoulder_roll_joint":   0.40,  # Phase 0.5에서 벌린 상태
            ".*_shoulder_yaw_joint":    0.0,
            ".*_elbow_pitch_joint":     0.20,
            ".*_elbow_roll_joint":      0.0,
            ".*_five_joint": 0.0, ".*_three_joint": 0.0, ".*_six_joint": 0.0,
            "left_one_joint": 0.0, "right_one_joint": 0.0,
            "left_two_joint": 0.0, "right_two_joint": 0.0,
            ".*_zero_joint": 0.0, ".*_four_joint": 0.0,
        }
        self.scene.robot.init_state.joint_vel = {".*": 0.0}

        # ── 리셋 ──────────────────────────────────────────────────────────────
        self.events.reset_base.params["pose_range"] = {
            "x": (-0.05, 0.05), "y": (-0.05, 0.05), "yaw": (-0.03, 0.03),
        }
        self.events.reset_base.params["velocity_range"] = {
            "x": (0.0, 0.0), "y": (0.0, 0.0), "z": (0.0, 0.0),
            "roll": (0.0, 0.0), "pitch": (0.0, 0.0), "yaw": (0.0, 0.0),
        }
        self.events.reset_robot_joints  = None  # type: ignore[assignment]
        self.events.base_external_force_torque = None  # type: ignore[assignment]

        # ── 액추에이터 ────────────────────────────────────────────────────────
        self.scene.robot.actuators["legs"].stiffness = {
            ".*_hip_pitch_joint": 200.0,
            ".*_hip_roll_joint":  150.0,
            ".*_hip_yaw_joint":   150.0,
            ".*_knee_joint":      200.0,
            "torso_joint":        150.0,
        }
        self.scene.robot.actuators["legs"].damping = {
            ".*_hip_pitch_joint": 15.0,
            ".*_hip_roll_joint":  12.0,
            ".*_hip_yaw_joint":   12.0,
            ".*_knee_joint":      15.0,
            "torso_joint":        12.0,
        }
        self.scene.robot.actuators["feet"].stiffness = {  # type: ignore[index]
            ".*_ankle_pitch_joint": 150.0,
            ".*_ankle_roll_joint":   80.0,
        }
        self.scene.robot.actuators["feet"].damping = {  # type: ignore[index]
            ".*_ankle_pitch_joint": 12.0,
            ".*_ankle_roll_joint":   8.0,
        }
        self.scene.robot.actuators["arms"].stiffness = {  # type: ignore[index]
            ".*_shoulder_pitch_joint": 100.0,
            ".*_shoulder_roll_joint":  100.0,
            ".*_shoulder_yaw_joint":    80.0,
            ".*_elbow_pitch_joint":    300.0,  # 팔꿈치 제어력 강화
            ".*_elbow_roll_joint":     120.0,
        }
        self.scene.robot.actuators["arms"].damping = {  # type: ignore[index]
            ".*_shoulder_pitch_joint": 12.0,
            ".*_shoulder_roll_joint":  10.0,
            ".*_shoulder_yaw_joint":    8.0,
            ".*_elbow_pitch_joint":    20.0,
            ".*_elbow_roll_joint":     20.0,
        }

        # ── 종료 조건 ─────────────────────────────────────────────────────────
        self.terminations.base_contact = None  # type: ignore[assignment]
        self.terminations.situp_fail = TermTerm(  # type: ignore[attr-defined]
            func=termination_situp,
            params={"asset_cfg": SceneEntityCfg("robot")},
        )

        # ── 보상: 기존 locomotion 보상 전체 비활성화 ──────────────────────────
        _disable = [
            "track_lin_vel_xy_exp", "track_ang_vel_z_exp", "lin_vel_z_l2",
            "ang_vel_xy_l2", "dof_pos_limits", "feet_air_time", "flat_orientation_l2",
            "base_height_l2", "undesired_contacts", "joint_deviation_hip",
            "joint_deviation_arms", "joint_deviation_fingers", "joint_deviation_torso",
            "feet_slide", "termination_penalty",
        ]
        for k in _disable:
            if hasattr(self.rewards, k):
                t = getattr(self.rewards, k)
                if t is not None:
                    t.weight = 0.0

        # ── Phase 2 핵심 보상 등록 ─────────────────────────────────────────────
        self.rewards.arm_sweep       = RewTerm(func=reward_arm_sweep,       weight=80.0)
        self.rewards.elbow_bend_2a   = RewTerm(func=reward_elbow_bend_2a,   weight=60.0)
        self.rewards.elbow_extend_2b = RewTerm(func=reward_elbow_extend_2b, weight=100.0)
        self.rewards.body_rise       = RewTerm(func=reward_body_rise,       weight=150.0)
        self.rewards.foot_traction   = RewTerm(func=reward_foot_traction,   weight=80.0)
        self.rewards.ankle_flat_2a   = RewTerm(func=reward_ankle_flat_2a,   weight=50.0)
        self.rewards.ankle_flex_2b   = RewTerm(func=reward_ankle_flex_2b,   weight=50.0)

        # A안 핵심 목표: 양 발바닥 밀착 + 안정적 쪼그라 앉기 (weight 가장 높음)
        self.rewards.stable_squat       = RewTerm(func=reward_stable_squat,    weight=300.0)

        self.rewards.arm_overload_pen   = RewTerm(func=penalty_arm_overload,   weight=-100.0)
        self.rewards.body_backward_pen  = RewTerm(func=penalty_body_backward,  weight=-200.0)
        self.rewards.forward_fall_pen   = RewTerm(func=penalty_forward_fall,   weight=-300.0)
        self.rewards.elbow_hyperext_pen = RewTerm(func=penalty_elbow_hyperext, weight=-500.0)
        self.rewards.elbow_overbend_pen = RewTerm(func=penalty_elbow_overbend, weight=-200.0)
        self.rewards.sp_forward_pen     = RewTerm(func=penalty_sp_forward,     weight=-300.0)
        self.rewards.ankle_positive_pen = RewTerm(func=penalty_ankle_positive, weight=-150.0)
        self.rewards.asymmetry_pen      = RewTerm(func=penalty_asymmetry,      weight=-20.0)
        self.rewards.elbow_roll_pen     = RewTerm(func=penalty_elbow_roll,     weight=-500.0)


@configclass
class G1SitupEnvCfg_PLAY(G1SitupEnvCfg):
    """플레이용: num_envs=4, 리셋 없음."""
    def __post_init__(self):
        super().__post_init__()
        self.episode_length_s = 60.0
        self.events.reset_base.params["pose_range"] = {
            "x": (0.0, 0.0), "y": (0.0, 0.0), "yaw": (0.0, 0.0),
        }
