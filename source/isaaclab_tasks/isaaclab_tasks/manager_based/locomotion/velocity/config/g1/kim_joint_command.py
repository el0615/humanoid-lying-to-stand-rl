import torch
import isaaclab.envs.mdp as mdp
import isaaclab.sim as sim_utils
from isaaclab.actuators import ImplicitActuatorCfg
from isaaclab.envs import ManagerBasedRLEnv
from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.sensors import ContactSensorCfg
from isaaclab.utils import configclass
from isaaclab_assets import G1_CFG  # isort: skip

from isaaclab_tasks.manager_based.locomotion.velocity.config.g1.kim_joint_command_mdp import (
    PHASE_DURATIONS,
    JointPoseCommandCfg,
    action_rate_l2,
    penalize_arm_body_penetration,
    penalize_arm_ground_support,
    penalize_base_roll,
    penalize_command_leg_deviation,
    penalize_command_arm_deviation,
    penalize_command_knee_deviation,
    penalize_command_ankle_pitch_deviation,
    penalize_feet_spread,
    penalize_ang_vel_z_l2,
    penalize_feet_off_ground,
    penalize_hip_roll_yaw,
    penalize_lin_vel_xy_l2,
    reward_command_torso_height,
    reward_command_joint_pose,
    reward_command_pelvis_height,
    reward_command_upright,
    reward_feet_contact_soft,
    reward_feet_flat,
    penalize_feet_stagger,
    penalize_symmetry,
    reward_command_com_over_feet,
    reward_stand_height,
    reward_pelvis_height_progress,
    reward_hip_knee_extension_progress,
)
from isaaclab_tasks.manager_based.locomotion.velocity.config.g1.rough_env_cfg import (
    G1Rewards,
    G1RoughEnvCfg,
)
from isaaclab_tasks.manager_based.locomotion.velocity.velocity_env_cfg import TerminationsCfg


G1_29DOF_USD_PATH = (
    "/home/robotics/IsaacLab/source/isaaclab_assets/isaaclab_assets/robots/"
    "g1_29dof_rev_1_0/g1_29dof_rev_1_0.usd"
)


def make_g1_29dof_cfg():
    cfg = G1_CFG.copy()
    cfg.spawn.usd_path = G1_29DOF_USD_PATH
    cfg.init_state.joint_pos = {
        ".*_hip_pitch_joint": -0.20,
        ".*_knee_joint": 0.42,
        ".*_ankle_pitch_joint": -0.23,
        ".*_shoulder_pitch_joint": 0.35,
        "left_shoulder_roll_joint": 0.16,
        "right_shoulder_roll_joint": -0.16,
        ".*_elbow_joint": 0.87,
        ".*_wrist_.*_joint": 0.0,
        "waist_.*_joint": 0.0,
    }
    cfg.actuators = {
        "legs": ImplicitActuatorCfg(
            joint_names_expr=[
                ".*_hip_yaw_joint",
                ".*_hip_roll_joint",
                ".*_hip_pitch_joint",
                ".*_knee_joint",
                "waist_.*_joint",
            ],
            effort_limit_sim=300,
            stiffness={
                ".*_hip_yaw_joint": 150.0,
                ".*_hip_roll_joint": 150.0,
                ".*_hip_pitch_joint": 200.0,
                ".*_knee_joint": 200.0,
                "waist_.*_joint": 200.0,
            },
            damping=5.0,
            armature=0.01,
        ),
        "feet": ImplicitActuatorCfg(
            joint_names_expr=[".*_ankle_pitch_joint", ".*_ankle_roll_joint"],
            effort_limit_sim=40,
            stiffness=20.0,
            damping=2.0,
            armature=0.01,
        ),
        "arms": ImplicitActuatorCfg(
            joint_names_expr=[
                ".*_shoulder_.*_joint",
                ".*_elbow_joint",
            ],
            effort_limit_sim=120,
            stiffness=40.0,
            damping=10.0,
            armature=0.01,
        ),
        "wrists": ImplicitActuatorCfg(
            joint_names_expr=[".*_wrist_.*_joint"],
            effort_limit_sim=50,
            stiffness=40.0,
            damping=10.0,
            armature=0.01,
        ),
    }
    return cfg


G1_29DOF_CFG = make_g1_29dof_cfg()


WARMUP_S = 2.0  # 에피소드 시작 후 안정화 대기 시간 (초)


@configclass
class G1JointCommandCommandsCfg:
    base_velocity: None = None  # type: ignore[assignment]
    joint_pose = JointPoseCommandCfg(
        resampling_time_range=(100000.0, 100000.0),
        warmup_s=WARMUP_S,
    )


@configclass
class G1JointCommandRewardsCfg(G1Rewards):
    termination_penalty: RewTerm | None = None
    track_lin_vel_xy_exp: RewTerm | None = None
    track_ang_vel_z_exp: RewTerm | None = None
    feet_air_time: RewTerm | None = None
    feet_slide: RewTerm | None = None
    dof_pos_limits: RewTerm | None = None
    joint_deviation_hip: RewTerm | None = None
    joint_deviation_arms: RewTerm | None = None
    joint_deviation_fingers: RewTerm | None = None
    joint_deviation_torso: RewTerm | None = None

    command_joint_pose: RewTerm | None = None
    command_joint_deviation: RewTerm | None = None
    command_leg_deviation: RewTerm | None = None
    command_arm_deviation: RewTerm | None = None
    command_knee_deviation: RewTerm | None = None
    command_ankle_pitch_deviation: RewTerm | None = None
    command_torso_height: RewTerm | None = None
    command_pelvis_height: RewTerm | None = None
    command_upright: RewTerm | None = None
    command_com_over_feet: RewTerm | None = None
    stand_height: RewTerm | None = None
    pelvis_height_progress: RewTerm | None = None
    hip_knee_extension_progress: RewTerm | None = None

    feet_contact: RewTerm | None = None
    feet_flat: RewTerm | None = None
    feet_spread_penalty: RewTerm | None = None
    feet_stagger_penalty: RewTerm | None = None
    feet_off_ground_penalty: RewTerm | None = None

    arm_support_penalty: RewTerm | None = None
    arm_body_penetration_penalty: RewTerm | None = None

    action_l2: RewTerm | None = None
    lin_vel_xy_l2: RewTerm | None = None
    base_roll_penalty: RewTerm | None = None
    joint_vel_l2: RewTerm | None = None
    hip_roll_yaw_penalty: RewTerm | None = None
    ang_vel_z_penalty: RewTerm | None = None
    symmetry_penalty: RewTerm | None = None


@configclass
class G1JointCommandTerminationsCfg(TerminationsCfg):
    pass


class G1JointCommandEnv(ManagerBasedRLEnv):
    """Warmup 기간 동안 action을 0으로 마스킹하는 커스텀 환경.

    처음 WARMUP_S초 동안 policy action을 무시하고 default pose(action=0)를 유지.
    로봇이 자연스럽게 땅에 안착된 후 동작을 시작.
    """

    def step(self, action: torch.Tensor):
        # episode_length_buf는 step() 호출 전의 현재 스텝 수
        elapsed = self.episode_length_buf.float() * self.step_dt
        # warmup 중이면 action = 0 → actuator가 default 관절 위치 유지
        warmup_mask = (elapsed < WARMUP_S).unsqueeze(-1)  # [N, 1]
        action = action * (~warmup_mask).float()
        return super().step(action)


@configclass
class G1JointCommandEnvCfg(G1RoughEnvCfg):
    commands: G1JointCommandCommandsCfg = G1JointCommandCommandsCfg()
    rewards: G1JointCommandRewardsCfg = G1JointCommandRewardsCfg()
    terminations: G1JointCommandTerminationsCfg = G1JointCommandTerminationsCfg()

    def __post_init__(self):
        super().__post_init__()

        self.episode_length_s = sum(PHASE_DURATIONS) + WARMUP_S
        self.terminations.base_contact = None  # type: ignore[assignment]

        self.scene.terrain.terrain_type = "plane"
        self.scene.terrain.terrain_generator = None
        self.curriculum.terrain_levels = None  # type: ignore[assignment]
        self.scene.height_scanner = None  # type: ignore[assignment]
        self.observations.policy.height_scan = None  # type: ignore[assignment]
        self.scene.terrain.physics_material = sim_utils.RigidBodyMaterialCfg(
            static_friction=1.0,
            dynamic_friction=1.0,
            restitution=0.0,
            friction_combine_mode="multiply",
            restitution_combine_mode="multiply",
        )

        self.scene.robot = G1_29DOF_CFG.replace(prim_path="{ENV_REGEX_NS}/Robot")  # type: ignore[attr-defined]
        self.scene.robot.spawn.activate_contact_sensors = True  # type: ignore[attr-defined]
        self.scene.robot.spawn.articulation_props = sim_utils.ArticulationRootPropertiesCfg(  # type: ignore[attr-defined]
            enabled_self_collisions=False,
            solver_position_iteration_count=8,
            solver_velocity_iteration_count=2,
        )
        self.scene.robot.spawn.rigid_props = sim_utils.RigidBodyPropertiesCfg(  # type: ignore[attr-defined]
            disable_gravity=False,
            retain_accelerations=False,
            linear_damping=0.0,
            angular_damping=0.0,
            max_linear_velocity=1000.0,
            max_angular_velocity=1000.0,
            max_depenetration_velocity=5.0,
        )
        self.scene.robot.actuators["legs"].effort_limit_sim = 200.0
        self.scene.num_envs = 4096

        self.scene.feet_contact = ContactSensorCfg(  # type: ignore[attr-defined]
            prim_path="{ENV_REGEX_NS}/Robot/.*_ankle_roll_link",
            history_length=3,
            track_air_time=True,
        )

        self.scene.robot.init_state.pos = (0.0, 0.0, 0.15)  # 낙하 최소화 (0.35→0.15)
        self.scene.robot.init_state.rot = (0.707, 0.0, -0.707, 0.0)
        self.scene.robot.init_state.joint_pos = {
            ".*_hip_yaw_joint": 0.0,
            ".*_hip_roll_joint": 0.0,
            "left_hip_pitch_joint": -0.15,
            "right_hip_pitch_joint": -0.15,
            "left_knee_joint": 0.35,
            "right_knee_joint": 0.35,
            "waist_.*_joint": 0.0,
            "left_ankle_pitch_joint": -0.2,
            "right_ankle_pitch_joint": -0.2,
            ".*_ankle_roll_joint": 0.0,
            "left_shoulder_pitch_joint": 0.0,
            "right_shoulder_pitch_joint": 0.0,
            "left_shoulder_roll_joint": 0.25,
            "right_shoulder_roll_joint": -0.25,
            ".*_shoulder_yaw_joint": 0.0,
            "left_elbow_joint": 0.9945,
            "right_elbow_joint": 0.9945,
            ".*_wrist_.*_joint": 0.0,
        }

        self.observations.policy.velocity_commands = None  # type: ignore[assignment]
        self.observations.policy.joint_pose_command = ObsTerm(  # type: ignore[assignment]
            func=mdp.generated_commands,
            params={"command_name": "joint_pose"},
        )

        self.actions.joint_pos.joint_names = [
            ".*_hip_yaw_joint",
            ".*_hip_roll_joint",
            ".*_hip_pitch_joint",
            ".*_knee_joint",
            ".*_ankle_pitch_joint",
            ".*_ankle_roll_joint",
            ".*_shoulder_pitch_joint",
            ".*_shoulder_roll_joint",
            ".*_shoulder_yaw_joint",
            ".*_elbow_joint",
        ]
        self.actions.joint_pos.scale = {
            ".*_hip_yaw_joint": 0.3,
            ".*_hip_roll_joint": 0.3,
            ".*_hip_pitch_joint": 0.5,
            ".*_knee_joint": 0.5,
            ".*_ankle_pitch_joint": 1.0,   # stiffness 40→20(절반), scale 2배
            ".*_ankle_roll_joint": 0.6,    # stiffness 40→20(절반), scale 2배
            ".*_shoulder_pitch_joint": 0.5,
            ".*_shoulder_roll_joint": 0.4,
            ".*_shoulder_yaw_joint": 0.3,
            ".*_elbow_joint": 0.5,
        }
        self.actions.joint_pos.clip = {
            ".*_knee_joint": (-0.5, 2.85),
            ".*_ankle_pitch_joint": (-0.6, 0.6),
        }

        self.events.reset_robot_joints = None  # type: ignore[assignment]
        self.events.push_robot = None  # type: ignore[assignment]
        # 팔이 지면에 닿아도 잘 미끄러지도록 elbow/wrist/hand 링크 마찰 낮춤
        # 지면 마찰(1.0) × 팔 링크 마찰(0.1) = 0.1 (multiply 모드)
        self.events.arm_low_friction = EventTerm(  # type: ignore[attr-defined]
            func=mdp.randomize_rigid_body_material,  # type: ignore[arg-type]
            mode="startup",
            params={
                "asset_cfg": SceneEntityCfg(
                    "robot",
                    body_names=[".*_elbow_link", ".*_wrist_.*_link"],
                ),
                "static_friction_range": (0.1, 0.1),
                "dynamic_friction_range": (0.05, 0.05),
                "restitution_range": (0.0, 0.0),
                "num_buckets": 8,
            },
        )
        self.events.reset_base.params["pose_range"] = {
            "x": (-0.05, 0.05),
            "y": (-0.05, 0.05),
            "yaw": (-0.05, 0.05),
        }
        self.events.reset_base.params["velocity_range"] = {
            "x": (0.0, 0.0),
            "y": (0.0, 0.0),
            "z": (0.0, 0.0),
            "roll": (0.0, 0.0),
            "pitch": (0.0, 0.0),
            "yaw": (0.0, 0.0),
        }

        self.rewards.lin_vel_z_l2 = None  # type: ignore[assignment]
        self.rewards.flat_orientation_l2 = None  # type: ignore[assignment]
        self.rewards.ang_vel_xy_l2.weight = -0.05
        self.rewards.dof_torques_l2.weight = -2.0e-6
        self.rewards.dof_acc_l2.weight = -2.0e-6
        self.rewards.action_rate_l2 = RewTerm(
            func=action_rate_l2,
            weight=-0.01,
            params={"phase_weights": (5.0, 3.0, 1.0, 1.0)},
        )
        self.rewards.command_joint_pose = RewTerm(
            func=reward_command_joint_pose,
            weight=15.0,
            params={"sigma": 0.3, "asset_cfg": SceneEntityCfg("robot"), "phase_weights": (1.0, 1.3, 1.5, 1.0)},
        )
        self.rewards.command_joint_deviation = None
        self.rewards.command_leg_deviation = RewTerm(
            func=penalize_command_leg_deviation,
            weight=-5.0,
            params={"max_penalty": 10.0, "asset_cfg": SceneEntityCfg("robot"), "phase_weights": (1.0, 5.0, 5.0, 1.0)},
        )
        self.rewards.command_arm_deviation = RewTerm(
            func=penalize_command_arm_deviation,
            weight=-4.0,
            params={"max_penalty": 5.0, "asset_cfg": SceneEntityCfg("robot"), "phase_weights": (1.0, 1.5, 3.0, 1.0)},
        )
        self.rewards.command_knee_deviation = RewTerm(
            func=penalize_command_knee_deviation,
            weight=-4.0,
            params={"max_penalty": 5.0, "asset_cfg": SceneEntityCfg("robot"), "phase_weights": (0.0, 2.0, 2.0, 1.0)},
        )
        self.rewards.command_ankle_pitch_deviation = RewTerm(
            func=penalize_command_ankle_pitch_deviation,
            weight=-4.0,
            params={"max_penalty": 3.0, "asset_cfg": SceneEntityCfg("robot"), "phase_weights": (0.0, 8.0, 4.0, 1.0)},
        )
        self.rewards.command_torso_height = RewTerm(
            func=reward_command_torso_height,
            weight=15.0,
            params={"sigma": 0.18, "asset_cfg": SceneEntityCfg("robot"), "phase_weights": (1.0, 1.0, 2.5, 1.0)},
        )
        self.rewards.command_pelvis_height = RewTerm(
            func=reward_command_pelvis_height,
            weight=4.0,
            params={"sigma": 0.16, "asset_cfg": SceneEntityCfg("robot"), "phase_weights": (1.0, 1.0, 2.0, 1.0)},
        )
        self.rewards.command_upright = RewTerm(
            func=reward_command_upright,
            weight=4.0,
            params={"asset_cfg": SceneEntityCfg("robot"), "phase_weights": (1.0, 1.0, 2.0, 1.0)},
        )
        self.rewards.command_com_over_feet = RewTerm(
            func=reward_command_com_over_feet,
            weight=30.0,
            params={
                "asset_cfg": SceneEntityCfg("robot"),
                "phase_weights": (0.0, 0.0, 0.0, 1.0),},
        )

        self.rewards.stand_height = RewTerm(
            func=reward_stand_height,
            weight=75.0,
            params={
                "target_height": 0.7043,
                "tolerance": 0.03,
                "asset_cfg": SceneEntityCfg("robot"),
                "phase_weights": (0.0, 0.0, 0.0, 1.0),},    
        )   

        self.rewards.feet_stagger_penalty = RewTerm(
            func=penalize_feet_stagger,
            weight=-20.0,
            params={
                "asset_cfg": SceneEntityCfg("robot"),
                "phase_weights": (0.0, 0.0, 0.0, 1.0),},
        )

        self.rewards.symmetry_penalty = RewTerm(
            func=penalize_symmetry,
            weight=-15.0,
            params={
                "asset_cfg": SceneEntityCfg("robot"),
                "phase_weights": (0.0, 0.0, 0.0, 1.0),},
        )
        self.rewards.feet_flat = RewTerm(
            func=reward_feet_flat,
            weight=2.0,
            params={"asset_cfg": SceneEntityCfg("robot"), "phase_weights": (1.0, 1.0, 1.0, 1.0)},
        )
        self.rewards.feet_contact = RewTerm(
            func=reward_feet_contact_soft,
            weight=1.6,
            params={"min_force": 10.0, "sensor_cfg": SceneEntityCfg("feet_contact"), "phase_weights": (0.0, 1.0, 1.0, 1.0)},
        )
        self.rewards.arm_support_penalty = RewTerm(
            func=penalize_arm_ground_support,
            weight=-5.0,
            params={"min_height": 0.16, "delay_s": 0.0, "asset_cfg": SceneEntityCfg("robot"), "phase_weights": (0.0, 0.0, 0.0, 1.0)},
        )
        self.rewards.feet_spread_penalty = RewTerm(
            func=penalize_feet_spread,
            weight=-10.0,
            params={"max_xy_dist": 0.30, "asset_cfg": SceneEntityCfg("robot")},
        )
        self.rewards.lin_vel_xy_l2 = RewTerm(
            func=penalize_lin_vel_xy_l2,
            weight=-3.0,
            params={"asset_cfg": SceneEntityCfg("robot")},
        )
        self.rewards.base_roll_penalty = RewTerm(
            func=penalize_base_roll,
            weight=-10.0,
            params={"asset_cfg": SceneEntityCfg("robot")},
        )
        self.rewards.joint_vel_l2 = RewTerm(
            func=mdp.joint_vel_l2,
            weight=-1.0e-3,
        )
        self.rewards.hip_roll_yaw_penalty = RewTerm(
            func=penalize_hip_roll_yaw,
            weight=-10.0,
            params={"asset_cfg": SceneEntityCfg("robot")},
        )
        self.rewards.ang_vel_z_penalty = RewTerm(
            func=penalize_ang_vel_z_l2,
            weight=-1.0,
            params={"asset_cfg": SceneEntityCfg("robot")},
        )
        self.rewards.feet_off_ground_penalty = RewTerm(
            func=penalize_feet_off_ground,
            weight=-2.0,
            params={
                "min_force": 1.0,
                "sensor_cfg": SceneEntityCfg("feet_contact"),
                "phase_weights": (1.0, 1.0, 1.0, 1.0),
            },
        )
        self.rewards.arm_body_penetration_penalty = RewTerm(
            func=penalize_arm_body_penetration,
            weight=-5.0,
            params={
                "phase_weights": (1.0, 1.0, 1.0, 1.0),
            },
        )


@configclass
class G1JointCommandPhase1EnvCfg(G1JointCommandEnvCfg):
    """Phase 1만 학습 — 눕기 자세 안정화 (10초 에피소드)."""

    def __post_init__(self):
        super().__post_init__()
        self.commands.joint_pose.phase_durations = (10.0,)
        self.episode_length_s = sum(self.commands.joint_pose.phase_durations) + WARMUP_S
        self.actions.joint_pos.clip = {".*_knee_joint": (-0.5, 2.5), ".*_ankle_pitch_joint": (-0.6, 0.6)}


@configclass
class G1JointCommandPhase2EnvCfg(G1JointCommandEnvCfg):
    """Phase 1(2.5초) → Phase 2(10초) 커리큘럼."""

    def __post_init__(self):
        super().__post_init__()
        self.commands.joint_pose.phase_durations = (5.0, 10.0)
        self.episode_length_s = sum(self.commands.joint_pose.phase_durations) + WARMUP_S
        self.actions.joint_pos.clip = {".*_knee_joint": (-0.5, 2.5), ".*_ankle_pitch_joint": (-0.6, 0.6)}


@configclass
class G1JointCommandPhase3EnvCfg(G1JointCommandEnvCfg):
    """Phase 1,2(각 2.5초) → Phase 3(10초) 커리큘럼."""

    def __post_init__(self):
        super().__post_init__()
        self.commands.joint_pose.phase_durations = (5.0, 10.0, 10.0)
        self.episode_length_s = sum(self.commands.joint_pose.phase_durations) + WARMUP_S


@configclass
class G1JointCommandPhase4EnvCfg(G1JointCommandEnvCfg):
    """Phase 1,2,3(각 2.5초) → Phase 4(10초) 커리큘럼."""

    def __post_init__(self):
        super().__post_init__()
        self.commands.joint_pose.phase_durations = (5.0, 10.0, 10.0, 5.0)
        self.episode_length_s = sum(self.commands.joint_pose.phase_durations) + WARMUP_S


@configclass
class G1KimPhase3To4EnvCfg(G1JointCommandEnvCfg):
    """Phase 3 자세 initpose → Phase 4(10초).

    Phase 3→4 전환만 집중 학습. start_phase_idx=3으로 PHASE_TARGETS[3]만 사용.
    """

    def __post_init__(self):
        super().__post_init__()
        self.commands.joint_pose.phase_durations = (10.0,)
        self.commands.joint_pose.start_phase_idx = 3  # Phase 4(idx=3)만 사용
        self.episode_length_s = sum(self.commands.joint_pose.phase_durations) + WARMUP_S

        # 초기 자세: Phase 3 타깃 (PHASE_TARGETS[2])
        self.scene.robot.init_state.pos = (0.0, 0.0, 0.8)
        self.scene.robot.init_state.rot = (0.991, 0.0, -0.131, 0.0)
        self.scene.robot.init_state.joint_pos = {
            ".*_hip_yaw_joint": 0.0,
            ".*_hip_roll_joint": 0.0,
            "left_hip_pitch_joint": -2.5,
            "right_hip_pitch_joint": -2.5,
            "left_knee_joint": 2.80,
            "right_knee_joint": 2.80,
            "waist_.*_joint": 0.0,
            "left_ankle_pitch_joint": -0.7,
            "right_ankle_pitch_joint": -0.7,
            ".*_ankle_roll_joint": 0.0,
            "left_shoulder_pitch_joint": 0.1,
            "right_shoulder_pitch_joint": 0.1,
            "left_shoulder_roll_joint": 0.3,
            "right_shoulder_roll_joint": -0.3,
            ".*_shoulder_yaw_joint": 0.0,
            "left_elbow_joint": 1.57,
            "right_elbow_joint": 1.57,
            ".*_wrist_.*_joint": 0.0,
        }

        # ── Phase 4 전용 보상 (Phase2To3 환경에 영향 없음) ─────────────────
        # [문제1 해결] 전체 신전 incentive: weight=30.0으로 동시 신전 gradient 확보
        self.rewards.pelvis_height_progress = RewTerm(
            func=reward_pelvis_height_progress,
            weight=30.0,
            params={"asset_cfg": SceneEntityCfg("robot"), "phase_weights": (0.0, 0.0, 0.0, 1.0)},
        )
        # [문제2 해결] 고관절·무릎·발목 Phase 4 목표 접근 보상 (발목 추가)
        # ankle_max_dev=0.33: Phase3(-0.53)→Phase4(-0.2) 범위
        self.rewards.hip_knee_extension_progress = RewTerm(
            func=reward_hip_knee_extension_progress,
            weight=20.0,
            params={"ankle_max_dev": 0.33, "asset_cfg": SceneEntityCfg("robot"), "phase_weights": (0.0, 0.0, 0.0, 1.0)},
        )
        # [문제3 해결] 발 지면 접촉 강제: 점프 시 큰 패널티 → 발 붙인 채 신전하도록 유도
        self.rewards.feet_off_ground_penalty = RewTerm(
            func=penalize_feet_off_ground,
            weight=-30.0,
            params={"min_force": 1.0, "sensor_cfg": SceneEntityCfg("feet_contact"), "phase_weights": (1.0, 1.0, 1.0, 1.0)},
        )
        # [문제4 해결] 전방 이동 억제: 앞으로 넘어지는 운동량 감소
        self.rewards.lin_vel_xy_l2 = RewTerm(
            func=penalize_lin_vel_xy_l2,
            weight=-15.0,
            params={"asset_cfg": SceneEntityCfg("robot")},
        )
        # Phase 4 phase_weights 3.0 복원 (best 버전 기준)
        self.rewards.command_joint_pose = RewTerm(
            func=reward_command_joint_pose,
            weight=15.0,
            params={"sigma": 0.3, "asset_cfg": SceneEntityCfg("robot"), "phase_weights": (1.0, 1.3, 1.5, 3.0)},
        )
        self.rewards.command_torso_height = RewTerm(
            func=reward_command_torso_height,
            weight=15.0,
            params={"sigma": 0.18, "asset_cfg": SceneEntityCfg("robot"), "phase_weights": (1.0, 1.0, 2.5, 3.0)},
        )
        self.rewards.command_pelvis_height = RewTerm(
            func=reward_command_pelvis_height,
            weight=4.0,
            params={"sigma": 0.16, "asset_cfg": SceneEntityCfg("robot"), "phase_weights": (1.0, 1.0, 2.0, 3.0)},
        )
        self.rewards.command_upright = RewTerm(
            func=reward_command_upright,
            weight=4.0,
            params={"asset_cfg": SceneEntityCfg("robot"), "phase_weights": (1.0, 1.0, 2.0, 3.0)},
        )
        self.rewards.command_leg_deviation = RewTerm(
            func=penalize_command_leg_deviation,
            weight=-5.0,
            params={"max_penalty": 10.0, "asset_cfg": SceneEntityCfg("robot"), "phase_weights": (1.0, 5.0, 5.0, 3.0)},
        )
        self.rewards.command_knee_deviation = RewTerm(
            func=penalize_command_knee_deviation,
            weight=-4.0,
            params={"max_penalty": 5.0, "asset_cfg": SceneEntityCfg("robot"), "phase_weights": (0.0, 2.0, 2.0, 3.0)},
        )
        # [팔 굽힘 문제] Phase 4에서 arm_deviation 패널티를 Phase 3 수준(3.0)으로 유지
        self.rewards.command_arm_deviation = RewTerm(
            func=penalize_command_arm_deviation,
            weight=-4.0,
            params={"max_penalty": 5.0, "asset_cfg": SceneEntityCfg("robot"), "phase_weights": (1.0, 1.5, 3.0, 3.0)},
        )
        # [발바닥 밀착] Phase 4에서 발바닥 전면 접촉 강제
        self.rewards.feet_flat = RewTerm(
            func=reward_feet_flat,
            weight=10.0,
            params={"asset_cfg": SceneEntityCfg("robot"), "phase_weights": (1.0, 1.0, 1.0, 3.0)},
        )


@configclass
class G1KimPhase2To3EnvCfg(G1JointCommandEnvCfg):
    """Phase 2 자세 initpose → Phase 2(10초) → Phase 3(10초).

    Phase 2~3 전환만 집중 학습. start_phase_idx=1로 PHASE_TARGETS[1], [2]만 사용.
    """

    def __post_init__(self):
        super().__post_init__()
        self.commands.joint_pose.phase_durations = (10.0, 10.0)
        self.commands.joint_pose.start_phase_idx = 1  # Phase 2(idx=1)부터 시작
        self.episode_length_s = sum(self.commands.joint_pose.phase_durations) + WARMUP_S

        # 초기 자세: Phase 2 타깃 (PHASE_TARGETS[1])
        self.scene.robot.init_state.pos = (0.0, 0.0, 0.15)
        self.scene.robot.init_state.rot = (0.707, 0.0, -0.707, 0.0)
        self.scene.robot.init_state.joint_pos = {
            ".*_hip_yaw_joint": 0.0,
            ".*_hip_roll_joint": 0.0,
            "left_hip_pitch_joint": -2.4,
            "right_hip_pitch_joint": -2.4,
            "left_knee_joint": 2.8,
            "right_knee_joint": 2.8,
            "waist_.*_joint": 0.0,
            "left_ankle_pitch_joint": -0.03,
            "right_ankle_pitch_joint": -0.03,
            ".*_ankle_roll_joint": 0.0,
            "left_shoulder_pitch_joint": 1.09,
            "right_shoulder_pitch_joint": 1.09,
            "left_shoulder_roll_joint": 0.3,
            "right_shoulder_roll_joint": -0.3,
            ".*_shoulder_yaw_joint": 0.0,
            "left_elbow_joint": 1.57,
            "right_elbow_joint": 1.57,
            ".*_wrist_.*_joint": 0.0,
        }
