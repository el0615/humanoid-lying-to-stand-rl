"""
=================================================================================
G1 로봇 기립 학습 환경 설정 - 등을 대고 누운 상태 (Supine Position)
=================================================================================
"""

import torch
import math
import isaaclab.envs.mdp as mdp
from isaaclab.utils import configclass
from isaaclab.managers import SceneEntityCfg, EventTermCfg as EventTerm, RewardTermCfg as RewTerm, TerminationTermCfg as TermTerm
from isaaclab.sensors import ContactSensorCfg 
from isaaclab_tasks.manager_based.locomotion.velocity.config.g1.rough_env_cfg import G1RoughEnvCfg


# [1] 커리큘럼 기반 HoST 보조 시스템
def apply_curriculum_host_assist(
    env, 
    env_ids, 
    asset_cfg: SceneEntityCfg, 
    target_height: float, 
    total_training_steps: int = 20000000
):
    asset = env.scene[asset_cfg.name]
    root_pos_w = asset.data.root_pos_w[env_ids]
    root_lin_vel = asset.data.root_lin_vel_w[env_ids]
    root_quat = asset.data.root_quat_w[env_ids]
    
    current_step = env.common_step_counter
    progress = min(1.0, current_step / float(total_training_steps))
    assist_factor = max(0.0, 1.0 - (progress * 1.67))  # 60% 지점에서 제거
    
    height_error = target_height - root_pos_w[:, 2]
    
    # Pitch 계산
    w, x, y, z = root_quat[:, 0], root_quat[:, 1], root_quat[:, 2], root_quat[:, 3]
    pitch = torch.atan2(2.0 * (w * y - z * x), 1.0 - 2.0 * (x * x + y * y))
    
    # 약한 보조력
    gravity_comp = 200.0 * assist_factor
    lift_force = 140.0 * height_error * assist_factor
    damping_force = 18.0 * root_lin_vel[:, 2] * assist_factor
    
    total_force_z = torch.clamp(
        gravity_comp + lift_force - damping_force, 
        min=0.0, 
        max=230.0
    )
    
    # 정상 자세면 보조 중단
    is_standing_well = (root_pos_w[:, 2] > (target_height * 0.86)) & (pitch > -0.1) & (pitch < 0.2)
    total_force_z[is_standing_well] = 0.0

    forces = torch.zeros((len(env_ids), asset.num_bodies, 3), device=env.device)
    forces[:, asset_cfg.body_ids[0], 2] = total_force_z
    
    asset.set_external_force_and_torque(forces, torch.zeros_like(forces), env_ids=env_ids, is_global=True)


# [2] 발 접지 보상
def feet_contact_reward(env, min_force: float = 10.0, sensor_cfg: SceneEntityCfg = SceneEntityCfg("contact_forces")):
    sensor = env.scene.sensors[sensor_cfg.name]
    forces = sensor.data.net_forces_w[:, :, 2]
    contact_count = torch.sum((forces > min_force).float(), dim=1)
    return contact_count


# [3] 앞쪽 균형 보상
def forward_balance_reward(env, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")):
    asset = env.scene[asset_cfg.name]
    root_quat = asset.data.root_quat_w
    
    w, x, y, z = root_quat[:, 0], root_quat[:, 1], root_quat[:, 2], root_quat[:, 3]
    pitch = torch.atan2(2.0 * (w * y - z * x), 1.0 - 2.0 * (x * x + y * y))
    
    target_pitch = 0.04  # 약 2.3도 앞으로
    pitch_error = torch.abs(pitch - target_pitch)
    
    return -pitch_error


# [4] 관절 안전 범위 보상
def joint_pos_limits_reward(env, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")):
    asset = env.scene[asset_cfg.name]
    joint_pos = asset.data.joint_pos
    soft_limits = asset.data.soft_joint_pos_limits
    
    range_mid = (soft_limits[:, :, 0] + soft_limits[:, :, 1]) / 2.0
    range_span = (soft_limits[:, :, 1] - soft_limits[:, :, 0]) / 2.0
    normalized_pos = (joint_pos - range_mid) / (range_span + 1e-6)
    
    penalty = torch.sum(torch.abs(normalized_pos) - 0.8, dim=1).clamp(min=0.0)
    return -penalty


@configclass
class G1HostEnvCfg(G1RoughEnvCfg):
    """
    G1 로봇 기립 학습 - 등을 대고 누운 상태 (Supine)
    얼굴이 위를 향하고 등이 바닥에 닿은 상태에서 일어서기
    """
    
    def __post_init__(self):
        super().__post_init__()

        # 환경 설정
        self.scene.terrain.terrain_type = "plane"
        self.scene.terrain.terrain_generator = None
        if hasattr(self.curriculum, "terrain_levels"):
            self.curriculum.terrain_levels = None

        # 센서 설정
        self.scene.contact_forces = ContactSensorCfg(
            prim_path="{ENV_REGEX_NS}/Robot/.*_ankle_roll_link", 
            history_length=3,
            track_air_time=True,
            debug_vis=False
        )

        # ========== 핵심: 등 대고 누운 초기 자세 ==========
        self.scene.robot.init_state.pos = (0.0, 0.0, 0.42)  # 충분한 높이
        
        # Y축 기준 +90도 = 등 대고 누움 (얼굴 위)
        self.scene.robot.init_state.rot = (0.707, 0.0, 0.707, 0.0)
        
        # 등 대고 누웠을 때 자연스러운 관절 각도
        self.scene.robot.init_state.joint_pos = {
            ".*_hip_pitch_joint": 0.2,   # 다리 약간 들림
            ".*_knee_joint": 0.4,         # 무릎 약간 굽힘
            ".*_hip_roll_joint": 0.0,
            ".*_hip_yaw_joint": 0.0,
            ".*_shoulder_.*": 0.0,
            ".*_elbow_.*": 0.0,
            "torso_joint": 0.0,
        }
        self.scene.robot.init_state.joint_vel = {".*": 0.0}

        # 액추에이터 강성
        self.scene.robot.actuators["legs"].stiffness = {
            ".*_hip_.*": 160.0,
            ".*_knee_joint": 260.0,
            "torso_joint": 160.0,
        }
        self.scene.robot.actuators["legs"].damping = {".*": 13.0}

        # HoST 보조
        self.events.apply_host_assist = EventTerm(
            func=apply_curriculum_host_assist,
            mode="interval",
            interval_range_s=(0.0, 0.0),
            params={
                "asset_cfg": SceneEntityCfg("robot", body_names="torso_link"),
                "target_height": 0.70,
                "total_training_steps": 15000000
            }
        )

        # 보상 설정
        self.rewards.stand_height = RewTerm(
            func=mdp.base_height_l2, 
            weight=28.0,
            params={"target_height": 0.78, "asset_cfg": SceneEntityCfg("robot")}
        )
        
        self.rewards.upright_posture = RewTerm(
            func=mdp.flat_orientation_l2, 
            weight=-5.0
        )
        
        self.rewards.forward_balance = RewTerm(
            func=forward_balance_reward,
            weight=12.0,
            params={"asset_cfg": SceneEntityCfg("robot")}
        )
        
        self.rewards.feet_contact = RewTerm(
            func=feet_contact_reward,
            weight=20.0,
            params={"sensor_cfg": SceneEntityCfg("contact_forces"), "min_force": 22.0}
        )
        
        self.rewards.joint_limits = RewTerm(
            func=joint_pos_limits_reward,
            weight=3.0,
            params={"asset_cfg": SceneEntityCfg("robot")}
        )
        
        self.rewards.action_rate = RewTerm(func=mdp.action_rate_l2, weight=-0.02)
        self.rewards.joint_acc = RewTerm(func=mdp.joint_acc_l2, weight=-1.0e-6)
        self.rewards.lin_vel_z = RewTerm(func=mdp.lin_vel_z_l2, weight=-1.5)
        
        # 불필요한 보상 제거
        for key in ['feet_air_time', 'track_lin_vel_xy_exp', 'track_ang_vel_z_exp', 
                    'undesired_contacts', 'dof_torques_l2']:
            if hasattr(self.rewards, key):
                reward_term = getattr(self.rewards, key)
                if reward_term is not None:
                    reward_term.weight = 0.0

        # 종료 조건
        self.terminations.base_contact = TermTerm(
            func=mdp.bad_orientation,
            params={"limit_angle": 155.0, "asset_cfg": SceneEntityCfg("robot")}
        )
        
        if hasattr(self.terminations, 'base_height'):
            self.terminations.base_height = TermTerm(
                func=mdp.root_height_below_minimum,
                params={"minimum_height": 0.22, "asset_cfg": SceneEntityCfg("robot")}
            )