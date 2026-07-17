import torch
import isaaclab.envs.mdp as mdp
import isaaclab.sim as sim_utils
from isaaclab.actuators import ImplicitActuatorCfg
from isaaclab.envs import ManagerBasedRLEnv
from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.managers import TerminationTermCfg as DoneTerm
from isaaclab.sensors import ContactSensorCfg
from isaaclab.utils import configclass
from isaaclab_assets import G1_CFG  # isort: skip

from isaaclab_tasks.manager_based.locomotion.velocity.config.g1.joint_command_mdp import (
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
    penalize_low_torso_height,
    penalize_feet_xy_vel,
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
            effort_limit_sim=40,  # 원래 값 복원
            stiffness=20.0,
            damping=2.0,
            armature=0.01,
        ),
        "arms": ImplicitActuatorCfg(
            joint_names_expr=[
                ".*_shoulder_.*_joint",
                ".*_elbow_joint",
            ],
            effort_limit_sim=120,  # 원래 값 복원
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
    feet_contact: RewTerm | None = None
    arm_support_penalty: RewTerm | None = None
    feet_spread_penalty: RewTerm | None = None
    action_l2: RewTerm | None = None
    lin_vel_xy_l2: RewTerm | None = None
    base_roll_penalty: RewTerm | None = None
    joint_vel_l2: RewTerm | None = None
    hip_roll_yaw_penalty: RewTerm | None = None
    ang_vel_z_penalty: RewTerm | None = None
    feet_off_ground_penalty: RewTerm | None = None
    arm_body_penetration_penalty: RewTerm | None = None
    feet_flat: RewTerm | None = None
    low_torso_height_penalty: RewTerm | None = None
    feet_xy_vel_penalty: RewTerm | None = None


@configclass
class G1JointCommandTerminationsCfg(TerminationsCfg):
    pass


class G1JointCommandEnv(ManagerBasedRLEnv):
    """Warmup 기간 동안 action을 0으로 마스킹하는 커스텀 환경.

    처음 WARMUP_S초 동안 policy action을 무시하고 default pose(action=0)를 유지.
    로봇이 자연스럽게 땅에 안착된 후 동작을 시작.
    set_phase1_policy()로 Phase 1 standalone policy를 등록하면
    Phase 1 구간 동안 학습 policy 대신 Phase 1 policy action이 주입된다.
    """

    def __init__(self, cfg, render_mode=None, **kwargs):
        super().__init__(cfg, render_mode, **kwargs)
        self._phase1_policy = None
        self._phase1_switch_s: float = 0.0
        self._cached_obs: torch.Tensor | None = None  # 이전 step의 post-step obs

    def set_phase1_policy(self, policy, switch_s: float):
        """Phase 1 standalone policy 등록. switch_s 이전 구간에 action 주입."""
        self._phase1_policy = policy
        self._phase1_switch_s = switch_s

    def step(self, action: torch.Tensor):
        elapsed = self.episode_length_buf.float() * self.step_dt
        warmup_mask = (elapsed < WARMUP_S).unsqueeze(-1)  # [N, 1]
        action = action * (~warmup_mask).float()

        # Phase 1 구간에 standalone policy action 주입 (캐싱된 obs 사용 → 이중 노이즈 방지)
        if self._phase1_policy is not None and self._cached_obs is not None:
            phase1_mask = (elapsed >= WARMUP_S) & (elapsed < self._phase1_switch_s)
            if torch.any(phase1_mask):
                with torch.inference_mode():
                    p1_action = self._phase1_policy(self._cached_obs)
                action = action.clone()
                action[phase1_mask] = p1_action[phase1_mask]

        result = super().step(action)
        # post-step obs 캐싱 (다음 step에서 Phase 1 policy에 전달)
        if self._phase1_policy is not None:
            obs_dict = result[0]
            if isinstance(obs_dict, dict):
                self._cached_obs = obs_dict["policy"]
        return result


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

        self.scene.robot.init_state.pos = (0.0, 0.0, 0.5)  # 낙하 최소화 (0.35→0.15)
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
            ".*_hip_pitch_joint": 1.5,
            ".*_knee_joint": 1.5,
            ".*_ankle_pitch_joint": 0.5,
            ".*_ankle_roll_joint": 0.2,
            ".*_shoulder_pitch_joint": 1.0,
            ".*_shoulder_roll_joint": 0.1,
            ".*_shoulder_yaw_joint": 0.3,
            ".*_elbow_joint": 0.1,
        }
        self.actions.joint_pos.clip = {
            ".*_knee_joint": (-0.5, 2.85),
            ".*_ankle_pitch_joint": (-0.6, 0.6),
        }

        self.events.reset_robot_joints = None  # type: ignore[assignment]
        self.events.push_robot = None  # type: ignore[assignment]
        # 손 마찰력 낮춤 → 팔이 바닥에서 미끄러지듯 상체를 세울 수 있게

        # self.events.hand_low_friction = EventTerm(  # type: ignore[attr-defined]
        #     func=mdp.randomize_rigid_body_material,  # type: ignore[arg-type]
        #     mode="startup",
        #     params={
        #         "asset_cfg": SceneEntityCfg("robot", body_names=[".*wrist_yaw_link"]),
        #         "static_friction_range": (0.1, 0.1),
        #         "dynamic_friction_range": (0.1, 0.1),
        #         "restitution_range": (0.0, 0.0),
        #         "num_buckets": 1,
        #     },
        # )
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
            params={"phase_weights": (1.0, 3.0, 1.0, 0.1)},
        )

        self.rewards.joint_vel_l2 = RewTerm(
            func=mdp.joint_vel_l2,
            weight=-1.0e-2,
        )

        self.rewards.command_joint_pose = RewTerm(
            func=reward_command_joint_pose,
            weight=15.0,
            params={"sigma": 0.3, "asset_cfg": SceneEntityCfg("robot"), "phase_weights": (1.0, 1.0, 1.5, 0.5), "phase4_interp_scale": True},
        )
        self.rewards.command_joint_deviation = None
        self.rewards.command_leg_deviation = RewTerm(
            func=penalize_command_leg_deviation,
            weight=-5.0,
            params={"max_penalty": 10.0, "asset_cfg": SceneEntityCfg("robot"), "phase_weights": (1.0, 5.0, 5.0, 0.0)},
        )
        self.rewards.command_arm_deviation = RewTerm(
            func=penalize_command_arm_deviation,
            weight=-4.0,
            params={"max_penalty": 5.0, "asset_cfg": SceneEntityCfg("robot"), "phase_weights": (1.0, 3.0, 3.0, 5.0)},
        )
        self.rewards.command_knee_deviation = RewTerm(
            func=penalize_command_knee_deviation,
            weight=-4.0,
            params={"max_penalty": 5.0, "asset_cfg": SceneEntityCfg("robot"), "phase_weights": (0.0, 2.0, 2.0, 0.0)},
        )
        self.rewards.command_ankle_pitch_deviation = RewTerm(
            func=penalize_command_ankle_pitch_deviation,
            weight=-4.0,
            params={"max_penalty": 3.0, "asset_cfg": SceneEntityCfg("robot"), "phase_weights": (0.0, 1.0, 1.0, 0.0)},
        )
        self.rewards.command_torso_height = RewTerm(
            func=reward_command_torso_height,
            weight=15.0,
            params={"sigma": 0.18, "asset_cfg": SceneEntityCfg("robot"), "phase_weights": (1.0, 1.0, 2.5, 5.0)},
        )
        self.rewards.command_pelvis_height = RewTerm(
            func=reward_command_pelvis_height,
            weight=4.0,
            params={"sigma": 0.16, "asset_cfg": SceneEntityCfg("robot"), "phase_weights": (1.0, 1.0, 2.0, 3.0)},
        )
        self.rewards.command_upright = RewTerm(
            func=reward_command_upright,
            weight=4.0,
            params={"asset_cfg": SceneEntityCfg("robot"), "phase_weights": (1.0, 1.0, 2.0, 5.0)},
        )
        self.rewards.command_com_over_feet = None
        self.rewards.feet_flat = RewTerm(
            func=reward_feet_flat,
            weight=10.0,
            params={"asset_cfg": SceneEntityCfg("robot"), "phase_weights": (0.0, 0.0, 0.0, 1.0)},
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
            weight=-5.0,
            params={"asset_cfg": SceneEntityCfg("robot")},
        )
        self.rewards.base_roll_penalty = RewTerm(
            func=penalize_base_roll,
            weight=-30.0,
            params={"asset_cfg": SceneEntityCfg("robot")},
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
                "phase_weights": (1.0, 1.0, 1.0, 30.0),
            },
        )
        self.rewards.arm_body_penetration_penalty = RewTerm(
            func=penalize_arm_body_penetration,
            weight=-5.0,
            params={
                "phase_weights": (1.0, 1.0, 1.0, 20.0),
            },
        )
        self.rewards.low_torso_height_penalty = RewTerm(
            func=penalize_low_torso_height,
            weight=-20.0,
            params={"phase_weights": (0.0, 0.0, 0.0, 1.0)},
        )
        self.rewards.feet_xy_vel_penalty = RewTerm(
            func=penalize_feet_xy_vel,
            weight=-5.0,
            params={"phase_weights": (0.0, 0.0, 0.0, 10.0)},
        )


@configclass
class G1JointCommandPhase1EnvCfg(G1JointCommandEnvCfg):

    def __post_init__(self):
        super().__post_init__()
        self.commands.joint_pose.phase_durations = (5.0,)
        self.episode_length_s = sum(self.commands.joint_pose.phase_durations) + WARMUP_S
        self.actions.joint_pos.clip = {".*_knee_joint": (-0.5, 2.5), ".*_ankle_pitch_joint": (-0.75, 0.6)}


@configclass
class G1JointCommandPhase2EnvCfg(G1JointCommandEnvCfg):

    def __post_init__(self):
        super().__post_init__()
        self.commands.joint_pose.phase_durations = (5.0, 10.0)
        self.commands.joint_pose.interp_s = (3.0, 3.0)
        self.episode_length_s = sum(self.commands.joint_pose.phase_durations) + WARMUP_S
        self.actions.joint_pos.clip = {".*_knee_joint": (-0.5, 2.85), ".*_ankle_pitch_joint": (-0.75, 0.6)}


@configclass
class G1JointCommandPhase3EnvCfg(G1JointCommandEnvCfg):

    def __post_init__(self):
        super().__post_init__()
        self.commands.joint_pose.phase_durations = (5.0, 6.0, 6.0)
        self.episode_length_s = sum(self.commands.joint_pose.phase_durations) + WARMUP_S
        self.commands.joint_pose.interp_s = (3.0, 3.0, 2.0)



@configclass
class G1JointCommandPhase4EnvCfg(G1JointCommandEnvCfg):

    def __post_init__(self):
        super().__post_init__()
        self.commands.joint_pose.phase_durations = (5.0, 6.0, 5.0, 6.0)  # Phase 3: 5.0s (checkpoint 학습 시간과 동일)
        self.episode_length_s = sum(self.commands.joint_pose.phase_durations) + WARMUP_S
        self.commands.joint_pose.interp_s = (3.0, 3.0, 2.0, 1.5)
        self.commands.joint_pose.arm_instant_phases = (3,)  # Phase 4 (index 3): 팔 즉시 target

