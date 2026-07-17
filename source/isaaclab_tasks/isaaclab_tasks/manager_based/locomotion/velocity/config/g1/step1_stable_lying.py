"""
Step 1: 초기 자세 안정화
목표: 지면에 등 대고 누운 채로 옆/뒤로 넘어지지 않고 안정적으로 유지
"""
from isaaclab.utils import configclass
from isaaclab.managers import SceneEntityCfg, RewardTermCfg as RewTerm
from isaaclab.terrains import TerrainImporterCfg
from isaaclab.actuators import ImplicitActuatorCfg
from isaaclab_tasks.manager_based.locomotion.velocity.config.g1.rough_env_cfg import G1RoughEnvCfg
import isaaclab.envs.mdp as mdp
import torch

def reward_no_roll(env, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")):
    """옆으로 절대 안 넘어지기"""
    asset = env.scene[asset_cfg.name]
    quat = asset.data.root_quat_w
    roll = 2.0 * (quat[:, 0] * quat[:, 1] + quat[:, 2] * quat[:, 3])
    severe_roll = torch.abs(roll) > 0.1
    penalty = torch.where(severe_roll, torch.tensor(-100.0, device=env.device), torch.tensor(0.0, device=env.device))
    reward = torch.exp(-torch.abs(roll) * 50.0) * 100.0
    return reward + penalty

def reward_no_yaw(env, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")):
    """뒤로 회전 안 하기"""
    asset = env.scene[asset_cfg.name]
    quat = asset.data.root_quat_w
    yaw = 2.0 * (quat[:, 0] * quat[:, 3] + quat[:, 1] * quat[:, 2])
    return torch.exp(-torch.abs(yaw) * 30.0) * 50.0

def reward_back_down(env, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")):
    """등이 위를 향하기"""
    asset = env.scene[asset_cfg.name]
    quat = asset.data.root_quat_w
    z_up = 2.0 * (quat[:, 1] * quat[:, 3] + quat[:, 0] * quat[:, 2])
    return torch.exp(-torch.abs(z_up - 1.0) * 30.0) * 80.0

def reward_no_movement(env, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")):
    """움직이지 않기"""
    asset = env.scene[asset_cfg.name]
    lin_vel = asset.data.root_lin_vel_w
    ang_vel = asset.data.root_ang_vel_w
    total_vel = torch.sum(lin_vel ** 2, dim=-1) + torch.sum(ang_vel ** 2, dim=-1)
    return torch.exp(-total_vel * 10.0) * 60.0

def reward_low_height(env, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")):
    """낮은 높이 유지"""
    asset = env.scene[asset_cfg.name]
    height = asset.data.root_pos_w[:, 2]
    target = 0.30
    return torch.exp(-torch.abs(height - target) * 20.0) * 40.0

@configclass
class Step1StableLyingCfg(G1RoughEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        
        self.scene.terrain = TerrainImporterCfg(prim_path="/World/ground", terrain_type="plane", collision_group=-1)
        self.curriculum.terrain_levels = None
        
        self.scene.robot.init_state.pos = (0.0, 0.0, 0.30)
        self.scene.robot.init_state.rot = (0.707, 0.0, -0.707, 0.0)
        
        self.scene.robot.init_state.joint_pos = {
            "torso_joint": 0.0,
            ".*_shoulder_pitch_joint": 0.0, ".*_elbow_pitch_joint": 0.0,
            ".*_hip_pitch_joint": 0.0, ".*_knee_joint": 0.0, ".*_ankle_pitch_joint": 0.0,
            ".*_hip_roll_joint": 0.0, ".*_hip_yaw_joint": 0.0,
            ".*_shoulder_roll_joint": 0.0, ".*_shoulder_yaw_joint": 0.0, ".*_elbow_roll_joint": 0.0
        }
        self.scene.robot.init_state.joint_vel = {".*": 0.0}
        
        self.scene.robot.actuators["legs"].stiffness = 100.0
        self.scene.robot.actuators["legs"].damping = 5.0
        self.scene.robot.actuators["arms"].stiffness = 50.0
        self.scene.robot.actuators["arms"].damping = 3.0
        
        self.actions.joint_pos.scale = 0.1
        
        self.rewards.no_roll = RewTerm(func=reward_no_roll, weight=10.0)
        self.rewards.no_yaw = RewTerm(func=reward_no_yaw, weight=5.0)
        self.rewards.back_down = RewTerm(func=reward_back_down, weight=8.0)
        self.rewards.no_movement = RewTerm(func=reward_no_movement, weight=6.0)
        self.rewards.low_height = RewTerm(func=reward_low_height, weight=4.0)
        
        for k in ['track_lin_vel_xy_exp', 'track_ang_vel_z_exp', 'lin_vel_z_l2', 'ang_vel_xy_l2', 'dof_torques_l2', 'dof_acc_l2', 'action_rate_l2', 'flat_orientation_l2']:
            if hasattr(self.rewards, k):
                t = getattr(self.rewards, k)
                if t: t.weight = 0.0
        
        self.commands = None
        self.terminations.base_contact = None
        self.terminations.illegal_contact = None
        self.episode_length_s = 10.0

@configclass
class Step1StableLyingCfg_PLAY(Step1StableLyingCfg):
    def __post_init__(self):
        super().__post_init__()
        self.episode_length_s = 10.0
