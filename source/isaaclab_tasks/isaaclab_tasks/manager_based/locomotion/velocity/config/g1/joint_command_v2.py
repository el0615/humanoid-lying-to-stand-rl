import torch
import isaaclab.envs.mdp as mdp
import isaaclab.sim as sim_utils
from isaaclab.actuators import ImplicitActuatorCfg
from isaaclab.envs import ManagerBasedRLEnv
from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.sensors import ContactSensorCfg
from isaaclab.utils import configclass
from isaaclab_assets import G1_CFG  # isort: skip

from isaaclab_tasks.manager_based.locomotion.velocity.config.g1.joint_command_mdp_v2 import (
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
    penalize_high_pelvis_height,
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
            effort_limit_sim=20,
            stiffness=20.0,
            damping=2.0,
            armature=0.01,
        ),
        "arms": ImplicitActuatorCfg(
            joint_names_expr=[
                ".*_shoulder_.*_joint",
                ".*_elbow_joint",
            ],
            effort_limit_sim=300,
            stiffness=40.0,
            damping=10.0,
            armature=0.01,
        ),
    }
    return cfg


G1_29DOF_CFG = make_g1_29dof_cfg()

WARMUP_S = 2.0


@configclass
class G1JointCommandCommandsCfg:
    base_velocity: None = None  # type: ignore[assignment]
    joint_pose = JointPoseCommandCfg(
        resampling_time_range=(100000.0, 100000.0),
        warmup_s=WARMUP_S,
    )


@configclass
class G1JointCommandRewardsCfgV2(G1Rewards):
    # ── G1Rewards에서 사용하지 않는 항목 비활성 ──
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

    # ── 공통 보상 (base에서 weight 설정, Phase와 무관) ──
    # lin_vel_z_l2, ang_vel_xy_l2, dof_torques_l2, dof_acc_l2, action_rate_l2 ← G1Rewards 상속
    # (G1RoughEnvCfg.__post_init__가 접근하므로 None 선언 금지 → post_init에서 None 처리)
    joint_vel_l2: RewTerm | None = None
    feet_spread_penalty: RewTerm | None = None
    hip_roll_yaw_penalty: RewTerm | None = None
    ang_vel_z_penalty: RewTerm | None = None

    # ── Phase별 보상 (기본 None, 각 Phase Cfg에서 활성화) ──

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
    feet_flat: RewTerm | None = None
    feet_off_ground_penalty: RewTerm | None = None
    feet_xy_vel_penalty: RewTerm | None = None

    base_roll_penalty: RewTerm | None = None
    lin_vel_xy_l2: RewTerm | None = None
    arm_body_penetration_penalty: RewTerm | None = None
    arm_support_penalty: RewTerm | None = None
    low_torso_height_penalty: RewTerm | None = None
    high_pelvis_height_penalty: RewTerm | None = None


@configclass
class G1JointCommandTerminationsCfg(TerminationsCfg):
    pass


class G1JointCommandEnvV2(ManagerBasedRLEnv):
    """Warmup 구간 동안 action을 0으로 마스킹하는 커스텀 환경."""

    def __init__(self, cfg, render_mode=None, **kwargs):
        super().__init__(cfg, render_mode, **kwargs)
        self._phase1_policy = None
        self._phase1_switch_s: float = 0.0
        self._cached_obs: torch.Tensor | None = None

    def set_phase1_policy(self, policy, switch_s: float):
        self._phase1_policy = policy
        self._phase1_switch_s = switch_s

    def step(self, action: torch.Tensor):
        elapsed = self.episode_length_buf.float() * self.step_dt
        warmup_mask = (elapsed < WARMUP_S).unsqueeze(-1)
        action = action * (~warmup_mask).float()

        if self._phase1_policy is not None and self._cached_obs is not None:
            phase1_mask = (elapsed >= WARMUP_S) & (elapsed < self._phase1_switch_s)
            if torch.any(phase1_mask):
                with torch.inference_mode():
                    p1_action = self._phase1_policy(self._cached_obs)
                action = action.clone()
                action[phase1_mask] = p1_action[phase1_mask]

        result = super().step(action)
        if self._phase1_policy is not None:
            obs_dict = result[0]
            if isinstance(obs_dict, dict):
                self._cached_obs = obs_dict["policy"]
        return result


@configclass
class G1JointCommandEnvCfgV2(G1RoughEnvCfg):
    commands: G1JointCommandCommandsCfg = G1JointCommandCommandsCfg()
    rewards: G1JointCommandRewardsCfgV2 = G1JointCommandRewardsCfgV2()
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
        self.scene.num_envs = 4096

        self.scene.feet_contact = ContactSensorCfg(  # type: ignore[attr-defined]
            prim_path="{ENV_REGEX_NS}/Robot/.*_ankle_roll_link",
            history_length=3,
            track_air_time=True,
        )

        self.scene.robot.init_state.pos = (0.0, 0.0, 0.5)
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
            ".*_hip_pitch_joint": 1.0,
            ".*_knee_joint": 1.0,
            ".*_ankle_pitch_joint": 0.5,
            ".*_ankle_roll_joint": 0.5,
            ".*_shoulder_pitch_joint": 0.8,
            ".*_shoulder_roll_joint": 0.3,
            ".*_shoulder_yaw_joint": 0.3,
            ".*_elbow_joint": 0.3,
        }

        self.events.reset_robot_joints = None  # type: ignore[assignment]
        self.events.push_robot = None  # type: ignore[assignment]
        self.events.reset_base.params["pose_range"] = {
            "x": (-0.05, 0.05),
            "y": (-0.05, 0.05),
            "yaw": (-0.05, 0.05),
        }
        self.events.reset_base.params["velocity_range"] = {
            "x": (0.0, 0.0), "y": (0.0, 0.0), "z": (0.0, 0.0),
            "roll": (0.0, 0.0), "pitch": (0.0, 0.0), "yaw": (0.0, 0.0),
        }

        # ═══════════════════════════════════════════════════════════════════
        # 공통 보상: 모든 Phase에서 동일하게 적용 (warmup 포함)
        # ═══════════════════════════════════════════════════════════════════
        self.rewards.lin_vel_z_l2.weight = -0.2  # type: ignore[assignment]
        self.rewards.flat_orientation_l2 = None  # type: ignore[assignment]
        self.rewards.action_rate_l2 = None  # G1RoughEnvCfg가 먼저 접근 후 여기서 None 처리
        self.rewards.ang_vel_xy_l2.weight = -0.05
        self.rewards.dof_torques_l2.weight = -2.0e-6
        self.rewards.dof_acc_l2.weight = -2.0e-5
        self.rewards.joint_vel_l2 = RewTerm(func=mdp.joint_vel_l2, weight=-1.0e-2)
        self.rewards.feet_spread_penalty = RewTerm(
            func=penalize_feet_spread,
            weight=-10.0,
            params={"max_xy_dist": 0.30, "asset_cfg": SceneEntityCfg("robot")},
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
        self.rewards.arm_body_penetration_penalty = RewTerm(
            func=penalize_arm_body_penetration,
            weight=-5.0,   # 2026-06-02 기준: -5 × phase_weight(1)=-5, Phase4는 -50으로 override
            params={"asset_cfg": SceneEntityCfg("robot")},
        )

        # ═══════════════════════════════════════════════════════════════════
        # Phase별 보상: 기본 None → 각 Phase Cfg에서 활성화
        # (action regularization / joint tracking / height / feet / stability)
        # ═══════════════════════════════════════════════════════════════════
        # 모두 dataclass에서 None으로 선언되어 있으므로 별도 설정 불필요


# ───────────────────────────────────────────────────────────────────────────────
# Phase 1: 상체 들기 (5s)
# ───────────────────────────────────────────────────────────────────────────────
@configclass
class G1JointCommandPhase1EnvCfgV2(G1JointCommandEnvCfgV2):

    def __post_init__(self):
        super().__post_init__()
        self.commands.joint_pose.phase_durations = (10.0,)  # Phase1 학습 실측값
        self.commands.joint_pose.interp_s = (3.0,)
        self.episode_length_s = sum(self.commands.joint_pose.phase_durations) + WARMUP_S

        self.rewards.action_rate_l2 = RewTerm(func=action_rate_l2, weight=-0.1) # -0.03 -> -0.1
        self.rewards.command_joint_pose = RewTerm(
            func=reward_command_joint_pose, weight=15.0,
            params={"sigma": 0.3, "asset_cfg": SceneEntityCfg("robot")},
        )
        self.rewards.command_torso_height = RewTerm(
            func=reward_command_torso_height, weight=10.0,
            params={"sigma": 0.18, "asset_cfg": SceneEntityCfg("robot")},
        )
        self.rewards.command_pelvis_height = RewTerm(
            func=reward_command_pelvis_height, weight=4.0,
            params={"sigma": 0.16, "asset_cfg": SceneEntityCfg("robot")},
        )
        # self.rewards.command_upright = RewTerm(
        #     func=reward_command_upright, weight=4.0,
        #     params={"asset_cfg": SceneEntityCfg("robot")},
        # )
        self.rewards.command_leg_deviation = RewTerm(
            func=penalize_command_leg_deviation, weight=-5.0,
            params={"max_penalty": 10.0, "asset_cfg": SceneEntityCfg("robot")},
        )
        self.rewards.command_arm_deviation = RewTerm(
            func=penalize_command_arm_deviation, weight=-8.0, #-5 -> -8
            params={"max_penalty": 5.0, "asset_cfg": SceneEntityCfg("robot")},
        )
        # feet_contact: Phase1 실효 0 → 설정 안 함
        self.rewards.feet_off_ground_penalty = RewTerm(
            func=penalize_feet_off_ground, weight=-10.0,
            params={"min_force": 1.0, "sensor_cfg": SceneEntityCfg("feet_contact")},
        )
        self.rewards.base_roll_penalty = RewTerm(
            func=penalize_base_roll, weight=-10.0,          # Phase1 학습 실측값
            params={"asset_cfg": SceneEntityCfg("robot")},
        )
        self.rewards.lin_vel_xy_l2 = RewTerm(
            func=penalize_lin_vel_xy_l2, weight=-3.0,       # Phase1 학습 실측값
            params={"asset_cfg": SceneEntityCfg("robot")},
        )
        self.rewards.high_pelvis_height_penalty = RewTerm(
            func=penalize_high_pelvis_height, weight=-100.0,
            params={"asset_cfg": SceneEntityCfg("robot")},
        )


# ───────────────────────────────────────────────────────────────────────────────
# Phase 2: 쪼그려 앉기 (6s)
# ───────────────────────────────────────────────────────────────────────────────
@configclass
class G1JointCommandPhase2EnvCfgV2(G1JointCommandEnvCfgV2):

    def __post_init__(self):
        super().__post_init__()
        self.commands.joint_pose.phase_durations = (5.0, 10.0)  # Phase2 학습 실측값
        self.commands.joint_pose.interp_s = (3.0, 3.0)
        self.episode_length_s = sum(self.commands.joint_pose.phase_durations) + WARMUP_S
        self.actions.joint_pos.clip = {".*_knee_joint": (-0.5, 2.85), ".*_ankle_pitch_joint": (-0.75, 0.6)}

        self.rewards.action_rate_l2 = RewTerm(func=action_rate_l2, weight=-0.03)   # -0.01×3.0
        self.rewards.command_joint_pose = RewTerm(
            func=reward_command_joint_pose, weight=15.0,
            params={"sigma": 0.3, "asset_cfg": SceneEntityCfg("robot")},
        )
        self.rewards.command_torso_height = RewTerm(
            func=reward_command_torso_height, weight=15.0,
            params={"sigma": 0.18, "asset_cfg": SceneEntityCfg("robot")},
        )
        self.rewards.command_pelvis_height = RewTerm(
            func=reward_command_pelvis_height, weight=4.0,
            params={"sigma": 0.16, "asset_cfg": SceneEntityCfg("robot")},
        )
        self.rewards.command_upright = RewTerm(
            func=reward_command_upright, weight=4.0,
            params={"asset_cfg": SceneEntityCfg("robot")},
        )
        self.rewards.command_leg_deviation = RewTerm(
            func=penalize_command_leg_deviation, weight=-25.0,  # -5×5.0
            params={"max_penalty": 10.0, "asset_cfg": SceneEntityCfg("robot")},
        )
        self.rewards.command_arm_deviation = RewTerm(
            func=penalize_command_arm_deviation, weight=-12.0,  # -4×3.0
            params={"max_penalty": 5.0, "asset_cfg": SceneEntityCfg("robot")},
        )
        self.rewards.command_knee_deviation = RewTerm(
            func=penalize_command_knee_deviation, weight=-8.0,  # -4×2.0
            params={"max_penalty": 5.0, "asset_cfg": SceneEntityCfg("robot")},
        )
        self.rewards.command_ankle_pitch_deviation = RewTerm(
            func=penalize_command_ankle_pitch_deviation, weight=-4.0,  # -4×1.0
            params={"max_penalty": 3.0, "asset_cfg": SceneEntityCfg("robot")},
        )
        self.rewards.feet_contact = RewTerm(
            func=reward_feet_contact_soft, weight=1.6,     # Phase2 학습 실측값
            params={"min_force": 10.0, "sensor_cfg": SceneEntityCfg("feet_contact")},
        )
        self.rewards.feet_off_ground_penalty = RewTerm(
            func=penalize_feet_off_ground, weight=-2.0,
            params={"min_force": 1.0, "sensor_cfg": SceneEntityCfg("feet_contact")},
        )
        self.rewards.base_roll_penalty = RewTerm(
            func=penalize_base_roll, weight=-10.0,          # Phase2 학습 실측값
            params={"asset_cfg": SceneEntityCfg("robot")},
        )
        self.rewards.lin_vel_xy_l2 = RewTerm(
            func=penalize_lin_vel_xy_l2, weight=-3.0,       # Phase2 학습 실측값
            params={"asset_cfg": SceneEntityCfg("robot")},
        )


# ───────────────────────────────────────────────────────────────────────────────
# Phase 3: 무릎 세우기 (5s)
# ───────────────────────────────────────────────────────────────────────────────
@configclass
class G1JointCommandPhase3EnvCfgV2(G1JointCommandEnvCfgV2):

    def __post_init__(self):
        super().__post_init__()
        self.commands.joint_pose.phase_durations = (5.0, 6.0, 4.0)  # Phase3 학습 실측값
        self.commands.joint_pose.interp_s = (3.0, 3.0, 2.0)
        self.episode_length_s = sum(self.commands.joint_pose.phase_durations) + WARMUP_S

        self.rewards.action_rate_l2 = RewTerm(func=action_rate_l2, weight=-0.01)
        self.rewards.command_joint_pose = RewTerm(
            func=reward_command_joint_pose, weight=22.5,   # 15×1.5
            params={"sigma": 0.3, "asset_cfg": SceneEntityCfg("robot")},
        )
        self.rewards.command_torso_height = RewTerm(
            func=reward_command_torso_height, weight=37.5,  # 15×2.5
            params={"sigma": 0.18, "asset_cfg": SceneEntityCfg("robot")},
        )
        self.rewards.command_pelvis_height = RewTerm(
            func=reward_command_pelvis_height, weight=8.0,  # 4×2.0
            params={"sigma": 0.16, "asset_cfg": SceneEntityCfg("robot")},
        )
        self.rewards.command_upright = RewTerm(
            func=reward_command_upright, weight=8.0,        # 4×2.0
            params={"asset_cfg": SceneEntityCfg("robot")},
        )
        self.rewards.command_leg_deviation = RewTerm(
            func=penalize_command_leg_deviation, weight=-25.0,  # -5×5.0
            params={"max_penalty": 10.0, "asset_cfg": SceneEntityCfg("robot")},
        )
        self.rewards.command_arm_deviation = RewTerm(
            func=penalize_command_arm_deviation, weight=-12.0,  # -4×3.0
            params={"max_penalty": 5.0, "asset_cfg": SceneEntityCfg("robot")},
        )
        self.rewards.command_knee_deviation = RewTerm(
            func=penalize_command_knee_deviation, weight=-8.0,  # -4×2.0
            params={"max_penalty": 5.0, "asset_cfg": SceneEntityCfg("robot")},
        )
        self.rewards.command_ankle_pitch_deviation = RewTerm(
            func=penalize_command_ankle_pitch_deviation, weight=-4.0,  # -4×1.0
            params={"max_penalty": 3.0, "asset_cfg": SceneEntityCfg("robot")},
        )
        self.rewards.feet_contact = RewTerm(
            func=reward_feet_contact_soft, weight=1.6,     # Phase3 학습 실측값
            params={"min_force": 10.0, "sensor_cfg": SceneEntityCfg("feet_contact")},
        )
        self.rewards.feet_off_ground_penalty = RewTerm(
            func=penalize_feet_off_ground, weight=-2.0,
            params={"min_force": 1.0, "sensor_cfg": SceneEntityCfg("feet_contact")},
        )
        self.rewards.base_roll_penalty = RewTerm(
            func=penalize_base_roll, weight=-10.0,          # Phase3 학습 실측값
            params={"asset_cfg": SceneEntityCfg("robot")},
        )
        self.rewards.lin_vel_xy_l2 = RewTerm(
            func=penalize_lin_vel_xy_l2, weight=-3.0,       # Phase3 학습 실측값
            params={"asset_cfg": SceneEntityCfg("robot")},
        )


# ───────────────────────────────────────────────────────────────────────────────
# Phase 4: 기립 (6s) — 2026-06-02 model_45050 실효값 기준
# ───────────────────────────────────────────────────────────────────────────────
@configclass
class G1JointCommandPhase4EnvCfgV2(G1JointCommandEnvCfgV2):

    def __post_init__(self):
        super().__post_init__()
        self.commands.joint_pose.phase_durations = (5.0, 6.0, 4.0, 6.0)  # Phase3 실측 4.0s
        self.commands.joint_pose.interp_s = (3.0, 3.0, 2.0, 3.0)
        self.episode_length_s = sum(self.commands.joint_pose.phase_durations) + WARMUP_S

        # action regularization: -0.01 × phase_weight 0.1 = -0.001
        self.rewards.action_rate_l2 = RewTerm(func=action_rate_l2, weight=-0.001)

        # 조인트 커맨드 풀 트래킹 (soft guide 아님): 15 × 1.0 × interp
        self.rewards.command_joint_pose = RewTerm(
            func=reward_command_joint_pose, weight=15.0,
            params={"sigma": 0.3, "asset_cfg": SceneEntityCfg("robot"), "interp_scale": True},
        )
        self.rewards.command_arm_deviation = RewTerm(
            func=penalize_command_arm_deviation, weight=-12.0,  # -4 × 3.0
            params={"max_penalty": 5.0, "asset_cfg": SceneEntityCfg("robot")},
        )
        # command_leg_deviation / knee_deviation: P4 실효 0 → 설정 안 함

        # 높이·직립: 2026-06-02 실효값
        self.rewards.command_torso_height = RewTerm(
            func=reward_command_torso_height, weight=45.0,   # 15 × 3.0
            params={"sigma": 0.18, "asset_cfg": SceneEntityCfg("robot")},
        )
        self.rewards.command_pelvis_height = RewTerm(
            func=reward_command_pelvis_height, weight=12.0,  # 4 × 3.0
            params={"sigma": 0.16, "asset_cfg": SceneEntityCfg("robot")},
        )
        self.rewards.command_upright = RewTerm(
            func=reward_command_upright, weight=20.0,        # 4 × 5.0
            params={"asset_cfg": SceneEntityCfg("robot")},
        )
        self.rewards.low_torso_height_penalty = RewTerm(
            func=penalize_low_torso_height, weight=-20.0,    # -20 × 1.0
            params={"asset_cfg": SceneEntityCfg("robot")},
        )

        # 발 관련
        self.rewards.feet_contact = RewTerm(
            func=reward_feet_contact_soft, weight=1.5,       # 1.5 × 1.0
            params={"min_force": 10.0, "sensor_cfg": SceneEntityCfg("feet_contact")},
        )
        self.rewards.feet_flat = RewTerm(
            func=reward_feet_flat, weight=10.0,              # 10 × 1.0
            params={"asset_cfg": SceneEntityCfg("robot")},
        )
        self.rewards.feet_off_ground_penalty = RewTerm(
            func=penalize_feet_off_ground, weight=-60.0,     # -2 × 30
            params={"min_force": 1.0, "sensor_cfg": SceneEntityCfg("feet_contact")},
        )
        # feet_xy_vel_penalty: 2026-06-02에 미존재 → None 유지

        # 안정성: 2026-06-02 실효값
        self.rewards.base_roll_penalty = RewTerm(
            func=penalize_base_roll, weight=-30.0,           # -30 × 1.0
            params={"asset_cfg": SceneEntityCfg("robot")},
        )
        self.rewards.lin_vel_xy_l2 = RewTerm(
            func=penalize_lin_vel_xy_l2, weight=-30.0,       # -30 (2026-06-02 기준)
            params={"asset_cfg": SceneEntityCfg("robot")},
        )
        self.rewards.arm_body_penetration_penalty = RewTerm(
            func=penalize_arm_body_penetration, weight=-50.0,  # -5 × 10
            params={"asset_cfg": SceneEntityCfg("robot")},
        )
        self.rewards.arm_support_penalty = RewTerm(
            func=penalize_arm_ground_support, weight=-5.0,   # -5 × 1.0
            params={"min_height": 0.16, "delay_s": 0.0, "asset_cfg": SceneEntityCfg("robot")},
        )
