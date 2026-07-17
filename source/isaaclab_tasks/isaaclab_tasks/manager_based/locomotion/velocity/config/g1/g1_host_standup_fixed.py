# Copyright (c) 2022-2024, The Isaac Lab Project Developers.
# SPDX-License-Identifier: BSD-3-Clause

import torch
import isaaclab.envs.mdp as mdp_std
from isaaclab.utils import configclass
from isaaclab.managers import SceneEntityCfg, EventTermCfg as EventTerm, RewardTermCfg as RewTerm, TerminationTermCfg as TermTerm
from isaaclab.sensors import ContactSensorCfg 
from isaaclab.terrains import TerrainImporterCfg
from isaaclab.actuators import ImplicitActuatorCfg
from isaaclab_tasks.manager_based.locomotion.velocity.config.g1.rough_env_cfg import G1RoughEnvCfg


def host_torso_height_reward(env, target_height: float = 0.75, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")):
    asset = env.scene[asset_cfg.name]
    height = asset.data.root_pos_w[:, 2]
    return torch.exp(-torch.abs(height - target_height) * 10.0) * 45.0


def host_upright_reward(env, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")):
    asset = env.scene[asset_cfg.name]
    quat = asset.data.root_quat_w
    w, x, y, z = quat[:, 0], quat[:, 1], quat[:, 2], quat[:, 3]
    up_vector_z = 1.0 - 2.0 * (x * x + y * y)
    return torch.clamp(up_vector_z, min=0.0, max=1.0) * 20.0


def host_orientation_reward(env, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")):
    asset = env.scene[asset_cfg.name]
    quat = asset.data.root_quat_w
    w, x, y, z = quat[:, 0], quat[:, 1], quat[:, 2], quat[:, 3]
    roll = torch.atan2(2.0 * (w * x + y * z), 1.0 - 2.0 * (x * x + y * y))
    pitch = torch.asin(torch.clamp(2.0 * (w * y - z * x), -1.0, 1.0))
    return torch.exp(-(torch.abs(roll) + torch.abs(pitch)) * 5.0) * 15.0


def init_supine_posture(env, env_ids, asset_cfg: SceneEntityCfg):
    asset = env.scene[asset_cfg.name]
    root_pos = torch.zeros((len(env_ids), 3), device=env.device)
    root_pos[:, 2] = 0.45
    root_rot = torch.zeros((len(env_ids), 4), device=env.device)
    root_rot[:, 0] = 0.707
    root_rot[:, 2] = -0.707
    
    # joint 수 가져오기
    num_joints = asset.data.joint_pos.shape[1]
    joint_pos = torch.zeros((len(env_ids), num_joints), device=env.device)
    joint_vel = torch.zeros((len(env_ids), num_joints), device=env.device)
    
    for i, name in enumerate(asset.joint_names):
        if "hip_yaw" in name: joint_pos[:, i] = 0.0
        elif "hip_roll" in name: joint_pos[:, i] = 0.0
        elif "hip_pitch" in name: joint_pos[:, i] = -0.2
        elif "knee" in name: joint_pos[:, i] = 0.5
        elif "ankle_pitch" in name: joint_pos[:, i] = -0.3
        elif "ankle_roll" in name: joint_pos[:, i] = 0.0
        elif "shoulder_pitch" in name: joint_pos[:, i] = 0.0
        elif "shoulder_roll" in name: joint_pos[:, i] = 0.2 if "left" in name else -0.2
        elif "shoulder_yaw" in name: joint_pos[:, i] = 0.0
        elif "elbow_pitch" in name: joint_pos[:, i] = 0.5
        elif "elbow_roll" in name: joint_pos[:, i] = 0.0
        elif "torso" in name: joint_pos[:, i] = 0.0
        else: joint_pos[:, i] = 0.0
    
    # 수정: 모든 env와 모든 joint에 적용
    asset.write_root_pose_to_sim(torch.cat([root_pos, root_rot], dim=-1), env_ids)
    asset.write_joint_position_to_sim(joint_pos, env_ids=env_ids)
    asset.write_joint_velocity_to_sim(joint_vel, env_ids=env_ids)


@configclass
class G1HoSTStandupEnvCfg(G1RoughEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        self.scene.terrain = TerrainImporterCfg(prim_path="/World/ground", terrain_type="plane", collision_group=-1)
        self.curriculum.terrain_levels = None
        self.scene.foot_contact_forces = ContactSensorCfg(prim_path="{ENV_REGEX_NS}/Robot/.*_ankle_roll_link", history_length=3, track_air_time=True, debug_vis=False)
        self.scene.hand_contact_forces = ContactSensorCfg(prim_path="{ENV_REGEX_NS}/Robot/.*_palm_link", history_length=3, track_air_time=False, debug_vis=False)
        self.scene.robot.init_state.pos = (0.0, 0.0, 0.45)
        self.scene.robot.init_state.rot = (0.707, 0.0, -0.707, 0.0)
        self.scene.robot.init_state.joint_pos = {
            ".*_hip_yaw_joint": 0.0, ".*_hip_roll_joint": 0.0, ".*_hip_pitch_joint": -0.2,
            ".*_knee_joint": 0.5, ".*_ankle_pitch_joint": -0.3, ".*_ankle_roll_joint": 0.0,
            ".*_shoulder_pitch_joint": 0.0, "left_shoulder_roll_joint": 0.2, "right_shoulder_roll_joint": -0.2,
            ".*_shoulder_yaw_joint": 0.0, ".*_elbow_pitch_joint": 0.5, ".*_elbow_roll_joint": 0.0, "torso_joint": 0.0,
        }
        self.scene.robot.init_state.joint_vel = {".*": 0.0}
        self.actions.joint_pos.scale = 0.25
        self.scene.robot.actuators["legs"] = ImplicitActuatorCfg(joint_names_expr=[".*_hip_yaw_joint", ".*_hip_roll_joint", ".*_hip_pitch_joint", ".*_knee_joint", "torso_joint"], effort_limit_sim=300, stiffness={".*_hip_yaw_joint": 150.0, ".*_hip_roll_joint": 150.0, ".*_hip_pitch_joint": 200.0, ".*_knee_joint": 200.0, "torso_joint": 200.0}, damping={".*_hip_yaw_joint": 5.0, ".*_hip_roll_joint": 5.0, ".*_hip_pitch_joint": 5.0, ".*_knee_joint": 5.0, "torso_joint": 5.0})
        self.scene.robot.actuators["feet"] = ImplicitActuatorCfg(joint_names_expr=[".*_ankle_pitch_joint", ".*_ankle_roll_joint"], effort_limit_sim=20, stiffness=20.0, damping=2.0)
        self.scene.robot.actuators["arms"] = ImplicitActuatorCfg(joint_names_expr=[".*_shoulder_pitch_joint", ".*_shoulder_roll_joint", ".*_shoulder_yaw_joint", ".*_elbow_pitch_joint", ".*_elbow_roll_joint"], effort_limit_sim=300, stiffness=40.0, damping=10.0)
        self.events.reset_robot_joints = EventTerm(func=init_supine_posture, mode="reset", params={"asset_cfg": SceneEntityCfg("robot")})
        self.terminations.base_contact = None
        self.terminations.illegal_contact = None
        self.rewards.torso_height = RewTerm(func=host_torso_height_reward, weight=1.0, params={"target_height": 0.75})
        self.rewards.upright = RewTerm(func=host_upright_reward, weight=1.0)
        self.rewards.orientation = RewTerm(func=host_orientation_reward, weight=1.0)
        self.rewards.action_rate = RewTerm(func=mdp_std.action_rate_l2, weight=-0.01)
        self.rewards.joint_acc = RewTerm(func=mdp_std.joint_acc_l2, weight=-2.5e-7)
        self.terminations.time_out = TermTerm(func=mdp_std.time_out)


@configclass
class G1HoSTStandupEnvCfg_PLAY(G1HoSTStandupEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        self.episode_length_s = 20.0
        self.viewer.resolution = (1920, 1080)
