"""
차렷 자세 확인 실험 환경
- G1 로봇을 목표 자세로 spawn
- 보상 없음, 물리 시뮬레이션만 실행
- play.py --print_height 로 관절값 및 높이 확인
"""

import isaaclab.sim as sim_utils
from isaaclab.utils import configclass
from isaaclab.sensors import ContactSensorCfg
from isaaclab_tasks.manager_based.locomotion.velocity.config.g1.rough_env_cfg import G1RoughEnvCfg
from isaaclab_assets import G1_CFG  # isort: skip


# 실험할 목표 자세 — 이 값이 실제로 어떤 자세인지 시뮬레이션으로 확인
EXPERIMENT_POSE = {
    # 다리
    "left_hip_pitch_joint":    -0.10,
    "right_hip_pitch_joint":   -0.10,
    ".*_hip_roll_joint":        0.0,
    ".*_hip_yaw_joint":         0.0,
    ".*_knee_joint":            0.30,
    ".*_ankle_pitch_joint":    -0.20,
    ".*_ankle_roll_joint":      0.0,
    # 몸통
    "torso_joint":              0.0,
    # 팔 — shoulder_pitch=0.3, elbow=0.97 자세 확인
    ".*_shoulder_pitch_joint":  0.15,
    "left_shoulder_roll_joint":  0.25,
    "right_shoulder_roll_joint": -0.25,
    ".*_shoulder_yaw_joint":    0.0,
    ".*_elbow_pitch_joint":     0.97,
    ".*_elbow_roll_joint":      0.0,
}


@configclass
class G1GetUpV2Cfg(G1RoughEnvCfg):

    def __post_init__(self):
        super().__post_init__()

        # Terrain: 평지
        self.scene.terrain.terrain_type = "plane"
        self.scene.terrain.terrain_generator = None
        self.curriculum.terrain_levels = None  # type: ignore[assignment]
        self.scene.height_scanner = None       # type: ignore[assignment]
        self.observations.policy.height_scan = None  # type: ignore[assignment]
        self.scene.terrain.physics_material = sim_utils.RigidBodyMaterialCfg(
            static_friction=1.0, dynamic_friction=1.0, restitution=0.0,
            friction_combine_mode="multiply", restitution_combine_mode="multiply",
        )

        self.viewer.eye = (2.0, 2.0, 1.5)
        self.viewer.lookat = (0.0, 0.0, 0.9)

        # Robot — stiffness 대폭 증가로 자세 유지
        self.scene.robot = G1_CFG.replace(prim_path="{ENV_REGEX_NS}/Robot")  # type: ignore[attr-defined]
        self.scene.num_envs = 4

        # 다리/발목 stiffness 대폭 증가 → PD가 강하게 자세 유지
        self.scene.robot.actuators["legs"].stiffness = {
            ".*_hip_yaw_joint":   2000.0,
            ".*_hip_roll_joint":  2000.0,
            ".*_hip_pitch_joint": 3000.0,
            ".*_knee_joint":      3000.0,
            "torso_joint":        2000.0,
        }
        self.scene.robot.actuators["legs"].damping = {
            ".*_hip_yaw_joint":   100.0,
            ".*_hip_roll_joint":  100.0,
            ".*_hip_pitch_joint": 100.0,
            ".*_knee_joint":      100.0,
            "torso_joint":        100.0,
        }
        self.scene.robot.actuators["feet"].stiffness = 500.0
        self.scene.robot.actuators["feet"].damping   = 50.0
        self.scene.robot.actuators["arms"].stiffness = 500.0
        self.scene.robot.actuators["arms"].damping   = 50.0

        # 목표 자세로 서서 spawn
        self.scene.robot.init_state.pos = (0.0, 0.0, 0.80)
        self.scene.robot.init_state.rot = (1.0, 0.0, 0.0, 0.0)
        self.scene.robot.init_state.joint_pos = EXPERIMENT_POSE
        self.scene.robot.init_state.joint_vel = {".*": 0.0}

        # Sensors
        self.scene.feet_contact = ContactSensorCfg(  # type: ignore[attr-defined]
            prim_path="{ENV_REGEX_NS}/Robot/.*_ankle_roll_link",
            history_length=3,
            track_air_time=True,
        )

        # Commands 비활성
        self.commands.base_velocity = None       # type: ignore[assignment]
        self.observations.policy.velocity_commands = None  # type: ignore[assignment]

        # Events 최소화
        self.events.reset_robot_joints = None    # type: ignore[assignment]
        self.events.push_robot = None            # type: ignore[assignment]
        self.events.base_external_force_torque = None  # type: ignore[assignment]
        self.events.reset_base.params["pose_range"] = {
            "x": (0.0, 0.0), "y": (0.0, 0.0), "yaw": (0.0, 0.0),
        }
        self.events.reset_base.params["velocity_range"] = {
            "x": (0.0, 0.0), "y": (0.0, 0.0), "z": (0.0, 0.0),
            "roll": (0.0, 0.0), "pitch": (0.0, 0.0), "yaw": (0.0, 0.0),
        }

        # 보상 전부 비활성 (super() 이후에 None 설정)
        self.rewards.track_lin_vel_xy_exp = None  # type: ignore[assignment]
        self.rewards.track_ang_vel_z_exp  = None  # type: ignore[assignment]
        self.rewards.lin_vel_z_l2         = None  # type: ignore[assignment]
        self.rewards.flat_orientation_l2  = None  # type: ignore[assignment]
        self.rewards.feet_air_time        = None  # type: ignore[assignment]
        self.rewards.undesired_contacts   = None  # type: ignore[assignment]
        self.rewards.feet_slide           = None  # type: ignore[assignment]
        self.rewards.joint_deviation_hip  = None  # type: ignore[assignment]
        self.rewards.joint_deviation_arms = None  # type: ignore[assignment]
        self.rewards.joint_deviation_fingers = None  # type: ignore[assignment]
        self.rewards.joint_deviation_torso   = None  # type: ignore[assignment]
        self.rewards.dof_pos_limits       = None  # type: ignore[assignment]
        self.rewards.termination_penalty  = None  # type: ignore[assignment]
        self.rewards.ang_vel_xy_l2.weight    = 0.0
        self.rewards.dof_torques_l2.weight   = 0.0
        self.rewards.dof_acc_l2.weight       = 0.0
        self.rewards.action_rate_l2.weight   = 0.0
