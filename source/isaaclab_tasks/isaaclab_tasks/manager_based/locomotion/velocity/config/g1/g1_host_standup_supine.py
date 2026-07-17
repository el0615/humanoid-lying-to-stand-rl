# Copyright (c) 2022-2024, The Isaac Lab Project Developers.
# SPDX-License-Identifier: BSD-3-Clause

"""
HoST G1 Standing-up from Supine Position (등 대고 누운 자세)
Reference: https://github.com/InternRobotics/HoST
"""

import torch
import isaaclab.envs.mdp as mdp
from isaaclab.utils import configclass
from isaaclab.managers import SceneEntityCfg, RewardTermCfg as RewTerm, TerminationTermCfg as TermTerm
from isaaclab.sensors import ContactSensorCfg
from isaaclab.terrains import TerrainImporterCfg
from isaaclab.actuators import ImplicitActuatorCfg
from isaaclab_tasks.manager_based.locomotion.velocity.config.g1.rough_env_cfg import G1RoughEnvCfg


# ==================== HoST 보상 함수 ====================

def host_height_reward(env, target: float = 0.75, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")):
    """ torso 높이 보상 """
    asset = env.scene[asset_cfg.name]
    height = asset.data.root_pos_w[:, 2]
    return torch.exp(-torch.abs(height - target) * 10.0) * 50.0


def host_upright_reward(env, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")):
    """ 수직 자세 보상 """
    asset = env.scene[asset_cfg.name]
    quat = asset.data.root_quat_w
    w, x, y, z = quat[:, 0], quat[:, 1], quat[:, 2], quat[:, 3]
    up_z = 1.0 - 2.0 * (x * x + y * y)
    return torch.clamp(up_z, 0.0, 1.0) * 30.0


def host_orientation_reward(env, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")):
    """ roll/pitch 0에 가까울수록 보상 """
    asset = env.scene[asset_cfg.name]
    quat = asset.data.root_quat_w
    w, x, y, z = quat[:, 0], quat[:, 1], quat[:, 2], quat[:, 3]
    roll = torch.atan2(2.0 * (w * x + y * z), 1.0 - 2.0 * (x * x + y * y))
    pitch = torch.asin(torch.clamp(2.0 * (w * y - z * x), -1.0, 1.0))
    return torch.exp(-(torch.abs(roll) + torch.abs(pitch)) * 5.0) * 20.0


def host_joint_default_reward(env, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")):
    """ 기본 자세(서있는 자세)에 가까울수록 보상 """
    asset = env.scene[asset_cfg.name]
    joint_pos = asset.data.joint_pos
    return torch.exp(-torch.mean(torch.square(joint_pos), dim=1) * 0.5) * 10.0


def host_symmetry_reward(env, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")):
    """ 양쪽 대칭성 보상 """
    asset = env.scene[asset_cfg.name]
    joint_pos = asset.data.joint_pos
    joint_names = asset.joint_names
    
    reward = torch.zeros(env.num_envs, device=env.device)
    count = 0
    
    for i, name in enumerate(joint_names):
        if 'left' in name:
            right_name = name.replace('left', 'right')
            if right_name in joint_names:
                j = joint_names.index(right_name)
                diff = torch.abs(joint_pos[:, i] + joint_pos[:, j])
                reward += torch.exp(-diff * 5.0)
                count += 1
    
    return (reward / max(count, 1)) * 15.0 if count > 0 else torch.zeros(env.num_envs, device=env.device)


def host_feet_contact_reward(env, sensor_cfg: SceneEntityCfg = SceneEntityCfg("foot_contact_forces")):
    """ 발바닥 접촉 보상 """
    sensor = env.scene.sensors[sensor_cfg.name]
    forces = sensor.data.net_forces_w[:, :, 2]
    
    if forces.shape[1] >= 2:
        left = forces[:, 0] > 15.0
        right = forces[:, 1] > 15.0
        both = left & right
        return torch.where(both, torch.tensor(20.0, device=env.device),
                          torch.where(left | right, torch.tensor(10.0, device=env.device),
                                     torch.tensor(0.0, device=env.device)))
    return torch.zeros(env.num_envs, device=env.device)


# ==================== 환경 설정 ====================

@configclass
class G1HoSTSupineEnvCfg(G1RoughEnvCfg):
    """ HoST: 등 대고 누운 자세에서 일어서기 """
    
    def __post_init__(self):
        super().__post_init__()

        # 1. 지형 (평평한 바닥)
        self.scene.terrain = TerrainImporterCfg(
            prim_path="/World/ground",
            terrain_type="plane",
            collision_group=-1,
        )
        self.curriculum.terrain_levels = None

        # 2. 접촉 센서
        self.scene.foot_contact_forces = ContactSensorCfg(
            prim_path="{ENV_REGEX_NS}/Robot/.*_ankle_roll_link",
            history_length=3,
            track_air_time=True,
        )

        # 3. 초기 자세: 등 대고 누운 자세 (supine)
        self.scene.robot.init_state.pos = (0.0, 0.0, 0.45)
        # 누운 자세: Y축 기준 -90도 회전
        self.scene.robot.init_state.rot = (0.707, 0.0, -0.707, 0.0)
        self.scene.robot.init_state.joint_pos = {
            # 다리 (약간 굽힌 상태)
            ".*_hip_yaw_joint": 0.0,
            ".*_hip_roll_joint": 0.0,
            ".*_hip_pitch_joint": -0.2,
            ".*_knee_joint": 0.5,
            ".*_ankle_pitch_joint": -0.3,
            ".*_ankle_roll_joint": 0.0,
            # 팔 (옆으로)
            ".*_shoulder_pitch_joint": 0.0,
            "left_shoulder_roll_joint": 0.2,
            "right_shoulder_roll_joint": -0.2,
            ".*_shoulder_yaw_joint": 0.0,
            ".*_elbow_pitch_joint": 0.5,
        }
        self.scene.robot.init_state.joint_vel = {".*": 0.0}

        # 4. 액션 스케일
        self.actions.joint_pos.scale = 0.3

        # 5. 액추에이터 (HoST 스타일)
        self.scene.robot.actuators["legs"] = ImplicitActuatorCfg(
            joint_names_expr=[".*_hip_.*", ".*_knee_.*", ".*_ankle_.*"],
            stiffness=100.0,
            damping=4.0,
        )
        self.scene.robot.actuators["arms"] = ImplicitActuatorCfg(
            joint_names_expr=[".*_shoulder_.*", ".*_elbow_.*"],
            stiffness=50.0,
            damping=2.0,
            effort_limit=60.0,
        )

        # 6. 종료 조건 제거
        self.terminations.base_contact = None
        self.terminations.illegal_contact = None

        # 7. HoST 보상 함수
        self.rewards.height = RewTerm(func=host_height_reward, weight=2.0)
        self.rewards.upright = RewTerm(func=host_upright_reward, weight=1.5)
        self.rewards.orientation = RewTerm(func=host_orientation_reward, weight=1.0)
        self.rewards.joint_default = RewTerm(func=host_joint_default_reward, weight=0.5)
        self.rewards.symmetry = RewTerm(func=host_symmetry_reward, weight=1.0)
        self.rewards.feet_contact = RewTerm(
            func=host_feet_contact_reward, 
            weight=0.5,
            params={"sensor_cfg": SceneEntityCfg("foot_contact_forces")}
        )
        
        # 8. 안정화 페널티
        self.rewards.action_rate = RewTerm(func=mdp.action_rate_l2, weight=-0.01)
        self.rewards.joint_acc = RewTerm(func=mdp.joint_acc_l2, weight=-1e-6)


@configclass
class G1HoSTSupineEnvCfg_PLAY(G1HoSTSupineEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        self.episode_length_s = 20.0
