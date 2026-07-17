import torch
import isaaclab.envs.mdp as mdp
import isaaclab.sim as sim_utils
import isaaclab.utils.math as math_utils
from isaaclab.utils import configclass
from isaaclab.managers import (
    SceneEntityCfg,
    RewardTermCfg as RewTerm,
    TerminationTermCfg as DoneTerm,
    EventTermCfg as EventTerm,
)
from isaaclab.sensors import ContactSensorCfg
from isaaclab_tasks.manager_based.locomotion.velocity.velocity_env_cfg import LocomotionVelocityRoughEnvCfg
from isaaclab_tasks.manager_based.locomotion.velocity.config.g1.rough_env_cfg import (
    G1RoughEnvCfg,
    G1Rewards,
)
from isaaclab_tasks.manager_based.locomotion.velocity.velocity_env_cfg import EventCfg, TerminationsCfg
from isaaclab_assets import G1_CFG  # isort: skip
import isaaclab_tasks.manager_based.locomotion.velocity.mdp as locomotion_mdp


G1_STAND_TARGET_POSE = {
    "left_hip_pitch_joint":       -0.10,
    "right_hip_pitch_joint":      -0.10,
    "left_hip_roll_joint":         0.0,
    "right_hip_roll_joint":        0.0,
    "left_hip_yaw_joint":          0.0,
    "right_hip_yaw_joint":         0.0,
    "left_knee_joint":             0.30,
    "right_knee_joint":            0.30,
    # ankle_pitch 패널티 제외 — 로봇이 자유롭게 균형 잡도록
    "left_ankle_roll_joint":       0.0,
    "right_ankle_roll_joint":      0.0,
    "torso_joint":                 0.0,
    "left_shoulder_pitch_joint":   0.15,
    "right_shoulder_pitch_joint":  0.15,
    "left_shoulder_roll_joint":    0.25,
    "right_shoulder_roll_joint":  -0.25,
    "left_shoulder_yaw_joint":     0.0,
    "right_shoulder_yaw_joint":    0.0,
    "left_elbow_pitch_joint":      0.97,
    "right_elbow_pitch_joint":     0.97,
    "left_elbow_roll_joint":       0.0,
    "right_elbow_roll_joint":      0.0,
}

# 실측값: pelvis 0.797m, head CoM 1.217m (공식 기립 자세 기준)
HEAD_TARGET_HEIGHT = 1.22

FOOT_YAW_JOINTS = {
    "left_hip_yaw_joint":     0.0,
    "right_hip_yaw_joint":    0.0,
    "left_ankle_roll_joint":  0.0,
    "right_ankle_roll_joint": 0.0,
}

# hip_yaw, ankle_roll은 foot_direction에서 처리
SYMMETRY_JOINT_PAIRS = [
    ("left_hip_pitch_joint",      "right_hip_pitch_joint"),
    ("left_hip_roll_joint",       "right_hip_roll_joint"),
    ("left_knee_joint",           "right_knee_joint"),
    ("left_ankle_pitch_joint",    "right_ankle_pitch_joint"),
    ("left_shoulder_pitch_joint", "right_shoulder_pitch_joint"),
    ("left_shoulder_roll_joint",  "right_shoulder_roll_joint"),
    ("left_elbow_pitch_joint",    "right_elbow_pitch_joint"),
]

_head_body_idx_cache: dict[int, int | None] = {}


def _get_head_body_idx(asset) -> int | None:
    aid = id(asset)
    if aid not in _head_body_idx_cache:
        idx = next((i for i, n in enumerate(asset.data.body_names) if n == "head_link"), None)
        _head_body_idx_cache[aid] = idx
    return _head_body_idx_cache[aid]


_LEG_JOINT_KEYWORDS  = ("hip", "knee", "ankle")
_ARM_JOINT_KEYWORDS  = ("shoulder", "elbow", "wrist")
_TORSO_JOINT_NAMES   = {"torso_joint"}


def _target_pose_mse(joint_pos, joint_names, device, dtype, keyword_filter=None, name_filter=None):
    if keyword_filter is not None:
        indices = [i for i, n in enumerate(joint_names)
                   if n in G1_STAND_TARGET_POSE and any(k in n for k in keyword_filter)]
    elif name_filter is not None:
        indices = [i for i, n in enumerate(joint_names)
                   if n in G1_STAND_TARGET_POSE and n in name_filter]
    else:
        indices = [i for i, n in enumerate(joint_names) if n in G1_STAND_TARGET_POSE]
    if not indices:
        return torch.zeros(joint_pos.shape[0], device=device)
    targets = torch.tensor(
        [G1_STAND_TARGET_POSE[joint_names[i]] for i in indices],
        dtype=dtype, device=device,
    )
    diff = joint_pos[:, indices] - targets
    return torch.sum(torch.square(diff), dim=-1) / len(indices)


def reward_head_height(
    env,
    target_height: float = HEAD_TARGET_HEIGHT,
    sigma: float = 0.50,
    min_force: float = 10.0,
    no_contact_scale: float = 0.2,
    sensor_cfg: SceneEntityCfg = SceneEntityCfg("feet_contact"),
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
):
    asset = env.scene[asset_cfg.name]
    sensor = env.scene.sensors[sensor_cfg.name]
    head_idx = _get_head_body_idx(asset)
    head_z = asset.data.body_com_pos_w[:, head_idx, 2] if head_idx is not None else asset.data.root_pos_w[:, 2]

    forces_norm = torch.norm(sensor.data.net_forces_w, dim=-1)
    any_foot_contact = forces_norm.gt(min_force).any(dim=-1).float()
    contact_scale = any_foot_contact + no_contact_scale * (1.0 - any_foot_contact)

    return torch.exp(-torch.square(head_z - target_height) / (sigma ** 2)) * contact_scale


def reward_feet_contact(
    env,
    min_force: float = 10.0,
    flatness_threshold: float = 0.9,
    sensor_cfg: SceneEntityCfg = SceneEntityCfg("feet_contact"),
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
):
    sensor = env.scene.sensors[sensor_cfg.name]
    asset = env.scene[asset_cfg.name]

    forces_norm = torch.norm(sensor.data.net_forces_w, dim=-1)
    contact_bool = (forces_norm > min_force).float()

    body_ids, _ = asset.find_bodies(asset_cfg.body_names)
    quat_w = asset.data.body_quat_w[:, body_ids, :]
    num_envs, num_bodies = quat_w.shape[0], len(body_ids)

    z_w = torch.zeros((num_envs * num_bodies, 3), device=asset.device)
    z_w[:, 2] = 1.0
    local_z = math_utils.quat_apply(quat_w.view(-1, 4), z_w)
    flat_bool = (local_z[:, 2].view(num_envs, num_bodies) > flatness_threshold).float()

    return torch.min(contact_bool * flat_bool, dim=1).values * 2.0


def reward_upright(env, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")):
    asset = env.scene[asset_cfg.name]
    return torch.clamp(-asset.data.projected_gravity_b[:, 2], min=0.0, max=1.0)


def reward_target_pose(
    env,
    start_height: float = 0.45,
    full_height: float = 0.68,
    sigma: float = 0.15,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
):
    asset = env.scene[asset_cfg.name]
    pelvis_z = asset.data.root_pos_w[:, 2]
    scale = torch.clamp((pelvis_z - start_height) / (full_height - start_height), min=0.0, max=1.0)
    mse = _target_pose_mse(asset.data.joint_pos, asset.data.joint_names,
                           asset.data.joint_pos.device, asset.data.joint_pos.dtype)
    return torch.exp(-mse / (sigma ** 2)) * scale


def reward_full_standup(
    env,
    height_threshold: float = 1.15,
    min_force: float = 10.0,
    sensor_cfg: SceneEntityCfg = SceneEntityCfg("feet_contact"),
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
):
    """head_link CoM이 height_threshold 이상 + 발 접지 시 고정 보너스."""
    asset = env.scene[asset_cfg.name]
    sensor = env.scene.sensors[sensor_cfg.name]
    head_idx = _get_head_body_idx(asset)
    head_z = asset.data.body_com_pos_w[:, head_idx, 2] if head_idx is not None else asset.data.root_pos_w[:, 2]
    forces_norm = torch.norm(sensor.data.net_forces_w, dim=-1)
    any_foot_contact = forces_norm.gt(min_force).any(dim=-1)
    return ((head_z > height_threshold) & any_foot_contact).float()


def penalize_torso_tilt(env, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")):
    asset = env.scene[asset_cfg.name]
    body_ids, _ = asset.find_bodies(asset_cfg.body_names)
    quat_w = asset.data.body_quat_w[:, body_ids, :].squeeze(1)
    z_w = torch.zeros((quat_w.shape[0], 3), device=asset.device)
    z_w[:, 2] = 1.0
    dot = math_utils.quat_apply(quat_w, z_w)[:, 2]
    return torch.clamp(1.0 - dot, min=0.0)


def penalize_airborne(
    env,
    min_force: float = 5.0,
    sensor_cfg: SceneEntityCfg = SceneEntityCfg("feet_contact"),
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
):
    asset = env.scene[asset_cfg.name]
    sensor = env.scene.sensors[sensor_cfg.name]
    forces_norm = torch.norm(sensor.data.net_forces_w, dim=-1)
    no_contact = (~forces_norm.gt(min_force).any(dim=-1)).float()
    is_above = (asset.data.root_pos_w[:, 2] > 0.30).float()
    return no_contact * is_above


def penalize_vertical_velocity(
    env,
    max_vz: float = 0.5,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
):
    asset = env.scene[asset_cfg.name]
    head_idx = _get_head_body_idx(asset)
    vz = asset.data.body_lin_vel_w[:, head_idx, 2] if head_idx is not None else asset.data.root_lin_vel_w[:, 2]
    return torch.square(torch.clamp(torch.abs(vz) - max_vz, min=0.0))


def penalize_xy_velocity(env, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")):
    asset = env.scene[asset_cfg.name]
    return torch.norm(asset.data.root_lin_vel_w[:, :2], dim=1)


def _pose_penalty_with_delay(env, asset, keyword_filter=None, name_filter=None, delay_s=3.0):
    elapsed = env.episode_length_buf * env.step_dt
    scale   = (elapsed > delay_s).float()
    mse = _target_pose_mse(
        asset.data.joint_pos, asset.data.joint_names,
        asset.data.joint_pos.device, asset.data.joint_pos.dtype,
        keyword_filter=keyword_filter, name_filter=name_filter,
    )
    return mse * scale


def penalize_target_pose_deviation(
    env, delay_s: float = 3.0, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
):
    """전체 관절 목표 자세 패널티 (delay_s초 후 활성)."""
    asset = env.scene[asset_cfg.name]
    return _pose_penalty_with_delay(env, asset, delay_s=delay_s)


def penalize_leg_pose_deviation(
    env, delay_s: float = 3.0, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
):
    """다리 관절(hip/knee/ankle) 목표 자세 패널티."""
    asset = env.scene[asset_cfg.name]
    return _pose_penalty_with_delay(env, asset, keyword_filter=_LEG_JOINT_KEYWORDS, delay_s=delay_s)


def penalize_arm_pose_deviation(
    env, delay_s: float = 3.0, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
):
    """팔 관절(shoulder/elbow/wrist) 목표 자세 패널티."""
    asset = env.scene[asset_cfg.name]
    return _pose_penalty_with_delay(env, asset, keyword_filter=_ARM_JOINT_KEYWORDS, delay_s=delay_s)


def penalize_torso_pose_deviation(
    env, delay_s: float = 3.0, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
):
    """몸통 관절(torso) 목표 자세 패널티."""
    asset = env.scene[asset_cfg.name]
    return _pose_penalty_with_delay(env, asset, name_filter=_TORSO_JOINT_NAMES, delay_s=delay_s)


def penalize_foot_direction(
    env,
    delay_s: float = 1.5,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
):
    asset = env.scene[asset_cfg.name]
    elapsed = env.episode_length_buf * env.step_dt
    scale = (elapsed > delay_s).float()
    joint_names = asset.data.joint_names
    indices = [i for i, n in enumerate(joint_names) if n in FOOT_YAW_JOINTS]
    if not indices:
        return torch.zeros(asset.data.joint_pos.shape[0], device=asset.data.joint_pos.device)
    targets = torch.tensor(
        [FOOT_YAW_JOINTS[joint_names[i]] for i in indices],
        dtype=asset.data.joint_pos.dtype, device=asset.data.joint_pos.device,
    )
    return torch.sum(torch.abs(asset.data.joint_pos[:, indices] - targets), dim=-1) * scale


def penalize_foot_orientation(
    env,
    delay_s: float = 2.0,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
):
    asset = env.scene[asset_cfg.name]
    elapsed = env.episode_length_buf * env.step_dt
    scale = (elapsed > delay_s).float()

    body_ids, _ = asset.find_bodies(asset_cfg.body_names)
    quat_w = asset.data.body_quat_w[:, body_ids, :]
    num_envs, num_bodies = quat_w.shape[0], len(body_ids)
    z_w = torch.zeros((num_envs * num_bodies, 3), device=asset.device)
    z_w[:, 2] = 1.0
    dot = math_utils.quat_apply(quat_w.view(-1, 4), z_w)[:, 2].view(num_envs, num_bodies)
    return torch.max(torch.abs(1.0 - dot), dim=1).values * scale


def penalize_asymmetry(
    env,
    delay_s: float = 2.0,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
):
    """좌우 관절 비대칭 패널티 (delay_s초 후 활성) — 가위 자세 방지.
    타겟 차이를 기준으로 비교하므로 shoulder_roll처럼 부호가 다른 경우도 정확하게 처리.
    """
    asset = env.scene[asset_cfg.name]
    elapsed = env.episode_length_buf * env.step_dt
    scale = (elapsed > delay_s).float()

    name_to_idx = {n: i for i, n in enumerate(asset.data.joint_names)}
    total = torch.zeros(asset.data.joint_pos.shape[0], device=asset.data.joint_pos.device)
    for left_name, right_name in SYMMETRY_JOINT_PAIRS:
        if left_name in name_to_idx and right_name in name_to_idx:
            actual_diff = (
                asset.data.joint_pos[:, name_to_idx[left_name]]
                - asset.data.joint_pos[:, name_to_idx[right_name]]
            )
            target_diff = (
                G1_STAND_TARGET_POSE.get(left_name, 0.0)
                - G1_STAND_TARGET_POSE.get(right_name, 0.0)
            )
            total = total + torch.abs(actual_diff - target_diff)
    return total * scale


def penalize_body_yaw(env, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")):
    asset = env.scene[asset_cfg.name]
    w, x, y, z = asset.data.root_quat_w.unbind(dim=-1)
    yaw = torch.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))
    return torch.abs(yaw)


def penalize_body_roll(env, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")):
    """루트(pelvis)의 roll 각도 절댓값 페널티 — 좌우 기울기 교정."""
    asset = env.scene[asset_cfg.name]
    w, x, y, z = asset.data.root_quat_w.unbind(dim=-1)
    roll = torch.atan2(2.0 * (w * x + y * z), 1.0 - 2.0 * (x * x + y * y))
    return torch.abs(roll)


def penalize_feet_distance(
    env,
    max_x_dist: float = 0.20,
    max_y_dist: float = 0.30,
    delay_s: float = 3.0,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
):
    """양발 사이의 XY 거리가 허용 범위를 초과하면 페널티 (delay_s초 후 활성)."""
    asset = env.scene[asset_cfg.name]
    elapsed = env.episode_length_buf * env.step_dt
    scale = (elapsed > delay_s).float()

    try:
        foot_ids, _ = asset.find_bodies(".*_ankle_roll_link")
        if len(foot_ids) < 2:
            return torch.zeros(asset.data.joint_pos.shape[0], device=asset.device)
    except Exception:
        return torch.zeros(asset.data.joint_pos.shape[0], device=asset.device)

    left_pos  = asset.data.body_pos_w[:, foot_ids[0], :2]   # (N, 2)
    right_pos = asset.data.body_pos_w[:, foot_ids[1], :2]   # (N, 2)
    diff = left_pos - right_pos                              # (N, 2)

    x_excess = torch.clamp(torch.abs(diff[:, 0]) - max_x_dist, min=0.0)
    y_excess = torch.clamp(torch.abs(diff[:, 1]) - max_y_dist, min=0.0)
    return (torch.square(x_excess) + torch.square(y_excess)) * scale


def penalize_feet_slide_standing(
    env,
    sensor_cfg: SceneEntityCfg = SceneEntityCfg("feet_contact"),
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
):
    return locomotion_mdp.feet_slide(env, sensor_cfg=sensor_cfg, asset_cfg=asset_cfg)


def terminate_on_fall_impact(
    env,
    max_fall_speed: float = 2.0,
    min_height: float = 0.4,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    asset = env.scene[asset_cfg.name]
    pelvis_z = asset.data.root_pos_w[:, 2]
    vz = asset.data.root_lin_vel_w[:, 2]
    return (pelvis_z > min_height) & (vz < -max_fall_speed)


@configclass
class G1GetUpRewardsCfg(G1Rewards):
    head_height: RewTerm | None = None
    feet_contact: RewTerm | None = None
    upright: RewTerm | None = None
    airborne_penalty: RewTerm | None = None
    vertical_vel_penalty: RewTerm | None = None
    target_pose_deviation: RewTerm | None = None
    leg_pose_deviation:    RewTerm | None = None
    arm_pose_deviation:    RewTerm | None = None
    torso_pose_deviation:  RewTerm | None = None
    target_pose_reward:    RewTerm | None = None
    full_standup_bonus: RewTerm | None = None
    foot_orientation: RewTerm | None = None
    foot_direction: RewTerm | None = None
    asymmetry_penalty: RewTerm | None = None
    body_yaw_penalty: RewTerm | None = None
    body_roll_penalty: RewTerm | None = None
    xy_vel_penalty: RewTerm | None = None
    torso_tilt_penalty: RewTerm | None = None
    feet_distance_penalty: RewTerm | None = None


@configclass
class G1GetUpTerminationsCfg(TerminationsCfg):
    fall_impact: DoneTerm | None = None


@configclass
class G1GetUpEventCfg(EventCfg):
    randomize_friction: EventTerm = EventTerm(
        func=mdp.randomize_rigid_body_material,  # type: ignore[arg-type]
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names=".*"),
            "static_friction_range": (0.5, 1.0),
            "dynamic_friction_range": (0.5, 1.0),
            "restitution_range": (0.0, 0.4),
            "num_buckets": 256,
            "make_consistent": True,
        },
    )
    randomize_joint_param: EventTerm = EventTerm(
        func=mdp.randomize_joint_parameters,  # type: ignore[arg-type]
        min_step_count_between_reset=720,
        mode="reset",
        params={
            "asset_cfg": SceneEntityCfg("robot", joint_names=".*"),
            "friction_distribution_params": (0.0, 0.05),
            "armature_distribution_params": (0.001, 0.05),
            "operation": "add",
            "distribution": "uniform",
        },
    )
    push_robot: EventTerm = EventTerm(
        func=mdp.push_by_setting_velocity,  # type: ignore[arg-type]
        mode="interval",
        interval_range_s=(8.0, 12.0),
        params={"velocity_range": {"x": (-0.3, 0.3), "y": (-0.3, 0.3)}},
    )


@configclass
class G1GetUpPhase1Cfg(G1RoughEnvCfg):# Loco
    events: G1GetUpEventCfg = G1GetUpEventCfg()
    rewards: G1GetUpRewardsCfg = G1GetUpRewardsCfg()
    terminations: G1GetUpTerminationsCfg = G1GetUpTerminationsCfg()

    def __post_init__(self):
        super().__post_init__()

        self.terminations.base_contact = None  # type: ignore[assignment]

        # push_robot은 G1RoughEnvCfg.__post_init__에서 None으로 덮어씌워지므로 재설정
        self.events.push_robot = EventTerm(
            func=mdp.push_by_setting_velocity,  # type: ignore[arg-type]
            mode="interval",
            interval_range_s=(8.0, 12.0),
            params={"velocity_range": {"x": (-0.3, 0.3), "y": (-0.3, 0.3)}},
        )

        # Terrain
        self.scene.terrain.terrain_type = "plane"
        self.scene.terrain.terrain_generator = None
        self.curriculum.terrain_levels = None  # type: ignore[assignment]
        self.scene.height_scanner = None  # type: ignore[assignment]
        self.observations.policy.height_scan = None  # type: ignore[assignment]
        self.scene.terrain.physics_material = sim_utils.RigidBodyMaterialCfg(
            static_friction=1.0, dynamic_friction=1.0, restitution=0.0,
            friction_combine_mode="multiply", restitution_combine_mode="multiply",
        )
        self.viewer.eye = (3.0, 3.0, 2.0)
        self.viewer.lookat = (0.0, 0.0, 0.5)

        # Robot
        self.scene.robot = G1_CFG.replace(prim_path="{ENV_REGEX_NS}/Robot")  # type: ignore[attr-defined]
        self.scene.robot.spawn.articulation_props = sim_utils.ArticulationRootPropertiesCfg(  # type: ignore[attr-defined]
            enabled_self_collisions=False,
            solver_position_iteration_count=8,
            solver_velocity_iteration_count=2,
        )
        self.scene.robot.spawn.rigid_props = sim_utils.RigidBodyPropertiesCfg(  # type: ignore[attr-defined]
            disable_gravity=False, retain_accelerations=False,
            linear_damping=0.0, angular_damping=0.0,
            max_linear_velocity=1000.0, max_angular_velocity=1000.0,
            max_depenetration_velocity=5.0,
        )
        self.scene.robot.actuators["legs"].effort_limit_sim = 200.0
        self.scene.num_envs = 4096

        # Sensors
        self.scene.feet_contact = ContactSensorCfg(  # type: ignore[attr-defined]
            prim_path="{ENV_REGEX_NS}/Robot/.*_ankle_roll_link",
            history_length=3,
            track_air_time=True,
        )

        # Initial state (lying on back)
        self.scene.robot.init_state.pos = (0.0, 0.0, 0.22)
        self.scene.robot.init_state.rot = (0.707, 0.0, 0.707, 0.0)
        self.scene.robot.init_state.joint_pos = {
            ".*_hip_pitch_joint":      0.8,
            ".*_knee_joint":           1.5,
            ".*_hip_roll_joint":       0.0,
            ".*_hip_yaw_joint":        0.0,
            ".*_shoulder_pitch_joint": 0.0,
            ".*_elbow_.*":             0.0,
            "torso_joint":             0.0,
        }

        # Commands
        self.commands.base_velocity = None  # type: ignore[assignment]
        self.observations.policy.velocity_commands = None  # type: ignore[assignment]

        # Events
        self.events.reset_robot_joints = None  # type: ignore[assignment]
        self.events.reset_base.params["pose_range"] = {
            "x":    (-0.05, 0.05),
            "y":    (-0.05, 0.05),
            "yaw":  (-0.05, 0.05),
            "roll": (-3.14159, 3.14159),  # 누운 축 기준으로 모든 방향 랜덤화
        }
        self.events.reset_base.params["velocity_range"] = {
            "x": (0.0, 0.0), "y": (0.0, 0.0), "z": (0.0, 0.0),
            "roll": (0.0, 0.0), "pitch": (0.0, 0.0), "yaw": (0.0, 0.0),
        }

        # Disable locomotion rewards
        self.rewards.feet_air_time = None  # type: ignore[assignment]
        self.rewards.track_lin_vel_xy_exp = None  # type: ignore[assignment]
        self.rewards.track_ang_vel_z_exp = None  # type: ignore[assignment]
        self.rewards.lin_vel_z_l2 = None  # type: ignore[assignment]
        self.rewards.flat_orientation_l2 = None  # type: ignore[assignment]
        self.rewards.feet_slide = None  # type: ignore[assignment]
        self.rewards.joint_deviation_hip = None  # type: ignore[assignment]
        self.rewards.joint_deviation_arms = None  # type: ignore[assignment]
        self.rewards.joint_deviation_fingers = None  # type: ignore[assignment]
        self.rewards.joint_deviation_torso = None  # type: ignore[assignment]
        self.rewards.dof_pos_limits = None  # type: ignore[assignment]
        self.rewards.termination_penalty = None  # type: ignore[assignment]
        self.rewards.ang_vel_xy_l2.weight = -0.5
        self.rewards.dof_torques_l2.weight = -1.0e-5
        self.rewards.action_rate_l2.weight = -0.05
        self.rewards.dof_acc_l2.weight = -1.0e-5


        # Rewards
        self.rewards.head_height = RewTerm(
            func=reward_head_height,
            weight=50.0,
            params={
                "target_height":    HEAD_TARGET_HEIGHT,
                "sigma":            0.15,
                "min_force":        10.0,
                "no_contact_scale": 0.2,
                "sensor_cfg":       SceneEntityCfg("feet_contact"),
                "asset_cfg":        SceneEntityCfg("robot"),
            },
        )
        self.rewards.feet_contact = RewTerm(
            func=reward_feet_contact,
            weight=3.0,
            params={
                "min_force":          10.0,
                "flatness_threshold": 0.9,
                "sensor_cfg":         SceneEntityCfg("feet_contact"),
                "asset_cfg":          SceneEntityCfg("robot", body_names=["left_ankle_roll_link", "right_ankle_roll_link"]),
            },
        )
        self.rewards.upright = RewTerm(
            func=reward_upright,
            weight=10.0,
            params={"asset_cfg": SceneEntityCfg("robot")},
        )
        self.rewards.airborne_penalty = RewTerm(
            func=penalize_airborne,
            weight=-30.0,
            params={
                "min_force":  5.0,
                "sensor_cfg": SceneEntityCfg("feet_contact"),
                "asset_cfg":  SceneEntityCfg("robot"),
            },
        )
        self.rewards.vertical_vel_penalty = RewTerm(
            func=penalize_vertical_velocity,
            weight=-10.0,
            params={"max_vz": 0.3, "asset_cfg": SceneEntityCfg("robot")},
        )
        self.rewards.target_pose_deviation = None  # type: ignore[assignment]
        self.rewards.leg_pose_deviation = RewTerm(
            func=penalize_leg_pose_deviation,
            weight=-30.0,
            params={"delay_s": 1.0, "asset_cfg": SceneEntityCfg("robot")},
        )
        self.rewards.arm_pose_deviation = RewTerm(
            func=penalize_arm_pose_deviation,
            weight=-20.0,
            params={"delay_s": 1.0, "asset_cfg": SceneEntityCfg("robot")},
        )
        self.rewards.torso_pose_deviation = RewTerm(
            func=penalize_torso_pose_deviation,
            weight=-10.0,
            params={"delay_s": 1.0, "asset_cfg": SceneEntityCfg("robot")},
        )
        self.rewards.full_standup_bonus = RewTerm(
            func=reward_full_standup,
            weight=30.0,
            params={
                "height_threshold": 1.20,
                "min_force":        10.0,
                "sensor_cfg":       SceneEntityCfg("feet_contact"),
                "asset_cfg":        SceneEntityCfg("robot"),
            },
        )
        self.rewards.feet_slide = RewTerm(
            func=penalize_feet_slide_standing,
            weight=-5.0,
            params={
                "sensor_cfg": SceneEntityCfg("feet_contact", body_names=".*_ankle_roll_link"),
                "asset_cfg":  SceneEntityCfg("robot", body_names=".*_ankle_roll_link"),
            },
        )
        self.rewards.foot_orientation = RewTerm(
            func=penalize_foot_orientation,
            weight=-30.0,
            params={
                "delay_s":    1.0,
                "asset_cfg":  SceneEntityCfg("robot", body_names=["left_ankle_roll_link", "right_ankle_roll_link"]),
            },
        )
        self.rewards.foot_direction = RewTerm(
            func=penalize_foot_direction,
            weight=-10.0,
            params={"delay_s": 1.0, "asset_cfg": SceneEntityCfg("robot")},
        )
        # self.rewards.body_yaw_penalty = RewTerm(
        #     func=penalize_body_yaw,
        #     weight=-10.0,
        #     params={"asset_cfg": SceneEntityCfg("robot")},
        # )
        self.rewards.body_roll_penalty = RewTerm(
            func=penalize_body_roll,
            weight=-50.0,
            params={"asset_cfg": SceneEntityCfg("robot")},
        )
        self.rewards.xy_vel_penalty = RewTerm(
            func=penalize_xy_velocity,
            weight=-50.0,
            params={"asset_cfg": SceneEntityCfg("robot")},
        )
        self.rewards.torso_tilt_penalty = RewTerm(
            func=penalize_torso_tilt,
            weight=-50.0,
            params={"asset_cfg": SceneEntityCfg("robot", body_names=["torso_link"])},
        )
        # self.rewards.asymmetry_penalty = RewTerm(
        #     func=penalize_asymmetry,
        #     weight=-5.0,
        #     params={"delay_s": 1.0, "asset_cfg": SceneEntityCfg("robot")},
        # )
        self.rewards.feet_distance_penalty = RewTerm(
            func=penalize_feet_distance,
            weight=-20.0,
            params={
                "max_x_dist": 0.15,
                "max_y_dist": 0.20,
                "delay_s":    1.0,
                "asset_cfg":  SceneEntityCfg("robot"),
            },
        )
