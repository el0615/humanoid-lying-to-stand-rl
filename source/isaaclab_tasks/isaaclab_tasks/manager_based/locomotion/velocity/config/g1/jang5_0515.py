# ==========================================================
# Copyright (c) 2022-2024, The Isaac Lab Project Developers.
# All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
# ==========================================================

from .mdp.host_rewards import *
from isaaclab.utils import configclass
from isaaclab.managers import SceneEntityCfg, RewardTermCfg as RewTerm, TerminationTermCfg as TermTerm, EventTermCfg as EventTerm
from isaaclab.terrains import TerrainImporterCfg
from isaaclab.actuators import ImplicitActuatorCfg 

from .rough_env_cfg import G1RoughEnvCfg
import isaaclab.envs.mdp as mdp_std
#from .mdp import *
from . import mdp 
import torch

# print("🔥 JANG5 ACTIVE")
# # ==========================================================
# # 🎚️ [CONTROL PANEL] PHASE 설정
# # 0: LYING DOWN -> L-SIT (바닥에 누운 상태에서 상체 일으켜 앉기)
# # 1: L-SIT -> SQUAT PREP (L-SIT에서 무릎 당겨 스쿼트 준비 자세로)
# # 2: SQUAT PREP -> STAND UP (스쿼트 일어서기!)
# # ==========================================================
# PHASE = 0
# # ==========================================================
# ==========================================================
# 🎚️ [CONTROL PANEL] PHASE 자동 설정 (수정됨)
# ==========================================================
# try:
#     # play.py나 Config에서 주입한 phase 값을 읽어옵니다.
#     # 만약 값이 없으면(AttributeError) 기본값 0을 사용합니다.
#     PHASE = env.cfg.env.phase 
# except (AttributeError, Exception):
#     PHASE = 0 

# print(f"🔥 JANG5 ACTIVE (Current Phase: {PHASE})")

# ----------------------------------------------------------
# [Helper Functions] 공통 및 Phase 별 보상 함수들
# ----------------------------------------------------------

def check_early_fall(env):
    return env.scene["robot"].data.root_pos_w[:, 2] < 0.10

def anti_roll_reward(env):
    projected_gravity = env.scene["robot"].data.projected_gravity_b
    roll_error = torch.square(projected_gravity[:, 1])
    return torch.exp(-roll_error * 30.0)

def anti_split_reward(env):
    joint_pos = env.scene["robot"].data.joint_pos
    joint_names = env.scene["robot"].joint_names
    target_indices = [i for i, n in enumerate(joint_names) if "hip_roll" in n or "hip_yaw" in n]
    if not target_indices: return torch.zeros(env.num_envs, device=env.device)
    split_error = torch.sum(torch.square(joint_pos[:, target_indices]), dim=-1)
    return torch.exp(-split_error * 15.0)

def root_xy_movement_penalty(env):
    """🚨 [꼼수 차단 6] 반동으로 몸이 앞/뒤/양옆으로 미끄러져 이동하는 현상 방지"""
    root_vel = env.scene["robot"].data.root_lin_vel_w
    return torch.sum(torch.square(root_vel[:, :2]), dim=-1)

def feet_stagger_penalty(env):
    """🚨 [신규 추가: 꼼수 차단 7] 발이 앞뒤로 엇갈리는(짝다리) 현상 방지 (X축 정렬)"""
    try: 
        foot_indices = env.scene["robot"].find_bodies(".*_ankle_roll_link")[0]
        if len(foot_indices) < 2: return torch.zeros(env.num_envs, device=env.device)
    except IndexError: 
        return torch.zeros(env.num_envs, device=env.device)
    
    x_pos_1 = env.scene["robot"].data.body_pos_w[:, foot_indices[0], 0]
    x_pos_2 = env.scene["robot"].data.body_pos_w[:, foot_indices[1], 0]
    error = torch.square(x_pos_1 - x_pos_2)
    return error

# --- [PHASE 0 전용 함수: 누운 상태 -> L-SIT] ---
def phase0_target_pose_reward(env):
    joint_pos = env.scene["robot"].data.joint_pos
    joint_names = env.scene["robot"].joint_names
    
    target_dict = {
        "left_hip_pitch_joint": -1.5931, "right_hip_pitch_joint": -1.5844, "torso_joint": -0.0217,
        "left_hip_roll_joint": -0.0296, "right_hip_roll_joint": -0.0056, "left_shoulder_pitch_joint": 1.2028,
        "right_shoulder_pitch_joint": 1.2175, "left_hip_yaw_joint": -0.0169, "right_hip_yaw_joint": 0.0033,
        "left_shoulder_roll_joint": -0.0132, "right_shoulder_roll_joint": -0.0072, "left_knee_joint": -0.0764,
        "right_knee_joint": -0.0741, "left_shoulder_yaw_joint": -0.0112, "right_shoulder_yaw_joint": 0.0418,
        "left_ankle_pitch_joint": -0.0315, "right_ankle_pitch_joint": -0.0672, "left_elbow_pitch_joint": 0.7955,
        "right_elbow_pitch_joint": 0.8025, "left_ankle_roll_joint": -0.0068, "right_ankle_roll_joint": 0.0240,
        "left_elbow_roll_joint": -0.0194, "right_elbow_roll_joint": 0.0660, "left_five_joint": -0.0157,
        "left_three_joint": 0.1345, "left_zero_joint": 0.0129, "right_five_joint": 0.0025,
        "right_three_joint": -0.1198, "right_zero_joint": 0.0583, "left_six_joint": 0.0000,
        "left_four_joint": 0.5953, "left_one_joint": 0.0132, "right_six_joint": 0.0174,
        "right_four_joint": -0.0102, "right_one_joint": 0.0120, "left_two_joint": 0.0064, "right_two_joint": -0.0225,
    }
    
    error = torch.zeros(env.num_envs, device=env.device)
    for keyword, target_angle in target_dict.items():
        indices = [i for i, n in enumerate(joint_names) if keyword in n]
        if indices: error += torch.sum(torch.square(joint_pos[:, indices] - target_angle), dim=-1)
            
    return torch.exp(-error * 0.1) 

def phase0_feet_down_penalty(env):
    try: 
        foot_indices = env.scene["robot"].find_bodies(".*_ankle_roll_link")[0]
        if len(foot_indices) == 0: return torch.zeros(env.num_envs, device=env.device)
    except IndexError: 
        return torch.zeros(env.num_envs, device=env.device)
    
    feet_z = env.scene["robot"].data.body_pos_w[:, foot_indices, 2]
    return torch.sum(torch.square(torch.clamp(feet_z - 0.1, min=0.0)), dim=-1) 

def phase0_straight_knee_reward(env):
    joint_pos = env.scene["robot"].data.joint_pos
    joint_names = env.scene["robot"].joint_names
    knee_indices = [i for i, n in enumerate(joint_names) if "knee" in n]
    if not knee_indices: return torch.ones(env.num_envs, device=env.device)
    return torch.exp(-torch.sum(torch.square(joint_pos[:, knee_indices]), dim=-1) * 20.0)

def phase0_butt_down_penalty(env):
    root_z = env.scene["robot"].data.root_pos_w[:, 2]
    return torch.square(torch.clamp(root_z - 0.25, min=0.0))

def phase0_torso_straight_penalty(env):
    joint_pos = env.scene["robot"].data.joint_pos
    joint_names = env.scene["robot"].joint_names
    torso_indices = [i for i, n in enumerate(joint_names) if "torso" in n]
    if not torso_indices: return torch.zeros(env.num_envs, device=env.device)
    return torch.sum(torch.square(joint_pos[:, torso_indices]), dim=-1)

def phase0_upper_body_up_reward(env):
    projected_gravity = env.scene["robot"].data.projected_gravity_b
    return torch.exp(-torch.square(projected_gravity[:, 2] + 1.0) * 10.0)

# --- [PHASE 1 전용 함수: L-SIT -> SQUAT PREP] ---
def posture_maintenance_reward(env):
    root_pos = env.scene["robot"].data.root_pos_w
    projected_gravity = env.scene["robot"].data.projected_gravity_b
    butt_error = torch.clamp(torch.abs(root_pos[:, 2] - 0.28) - 0.05, min=0.0)
    butt_score = torch.exp(-butt_error * 20.0)
    upright_score = torch.exp(-torch.square(projected_gravity[:, 2] + 1.0) * 5.0)
    return butt_score * upright_score

def phase1_target_pose_reward(env):
    joint_pos = env.scene["robot"].data.joint_pos
    joint_names = env.scene["robot"].joint_names
    
    target_dict = {
        "torso_joint": 0.0, "hip_pitch": -2.3, "knee": 2.5, "ankle_pitch": -0.6, "ankle_roll": 0.0, 
        "hip_roll": 0.0, "hip_yaw": 0.0, "shoulder_pitch": 1.2, "shoulder_roll": 0.0,
        "shoulder_yaw": 0.0, "elbow_pitch": 0.8 
    }
    
    error = torch.zeros(env.num_envs, device=env.device)
    for keyword, target_angle in target_dict.items():
        indices = [i for i, n in enumerate(joint_names) if keyword in n]
        if indices: error += torch.sum(torch.square(joint_pos[:, indices] - target_angle), dim=-1)
            
    return torch.exp(-error * 0.05)

def freeze_arms_penalty(env):
    joint_pos = env.scene["robot"].data.joint_pos
    joint_names = env.scene["robot"].joint_names
    target_dict = {"shoulder_pitch": 1.2, "elbow_pitch": 0.8}
    penalty = torch.zeros(env.num_envs, device=env.device)
    for keyword, target_angle in target_dict.items():
        indices = [i for i, n in enumerate(joint_names) if keyword in n]
        if indices: penalty += torch.sum(torch.square(joint_pos[:, indices] - target_angle), dim=-1)
    return torch.clamp(penalty, max=10.0) 

# --- [PHASE 2 전용/공용 페널티] ---
def phase2_stand_pose_reward(env):
    joint_pos = env.scene["robot"].data.joint_pos
    joint_names = env.scene["robot"].joint_names
    
    target_dict = {
        "torso_joint": 0.0, "hip_pitch": -0.20, "knee": 0.42, "ankle_pitch": -0.22, 
        "ankle_roll": 0.0, "hip_roll": 0.0, "hip_yaw": 0.0, "shoulder_pitch": 0.0, 
        "shoulder_roll": 0.0, "shoulder_yaw": 0.0, "elbow_pitch": 0.0,
    }
    
    error = torch.zeros(env.num_envs, device=env.device)
    for keyword, target_angle in target_dict.items():
        indices = [i for i, n in enumerate(joint_names) if keyword in n]
        if indices: error += torch.sum(torch.square(joint_pos[:, indices] - target_angle), dim=-1)
        
    # 🔥 [수정 포인트] error 스케일을 0.5에서 0.1로 더 파격적으로 낮췄습니다!
    return torch.exp(-error * 0.1)  

def stand_height_reward(env):
    root_z = env.scene["robot"].data.root_pos_w[:, 2]
    height_error = torch.clamp(torch.abs(root_z - 0.74) - 0.02, min=0.0)
    return torch.exp(-height_error * 10.0)

def com_over_feet_reward(env):
    root_pos = env.scene["robot"].data.root_pos_w
    try: foot_indices = env.scene["robot"].find_bodies(".*_ankle_roll_link")[0]
    except IndexError: return torch.zeros(env.num_envs, device=env.device)
    feet_pos_xy = env.scene["robot"].data.body_pos_w[:, foot_indices, :2]
    feet_center_xy = torch.mean(feet_pos_xy, dim=1)
    distance_xy = torch.norm(root_pos[:, :2] - feet_center_xy, dim=1)
    return torch.exp(-distance_xy * 15.0)

def anti_twist_reward(env):
    joint_pos = env.scene["robot"].data.joint_pos
    joint_names = env.scene["robot"].joint_names
    torso_indices = [i for i, n in enumerate(joint_names) if "torso" in n]
    if not torso_indices: return torch.ones(env.num_envs, device=env.device)
    return torch.exp(-torch.sum(torch.square(joint_pos[:, torso_indices]), dim=-1) * 20.0)

def anti_split_penalty(env):
    joint_pos = env.scene["robot"].data.joint_pos
    joint_names = env.scene["robot"].joint_names
    target_indices = [i for i, n in enumerate(joint_names) if "hip_roll" in n or "hip_yaw" in n]
    if not target_indices: return torch.zeros(env.num_envs, device=env.device)
    return torch.sum(torch.square(joint_pos[:, target_indices]), dim=-1)

def feet_distance_penalty(env):
    try: 
        foot_indices = env.scene["robot"].find_bodies(".*_ankle_roll_link")[0]
        if len(foot_indices) < 2: return torch.zeros(env.num_envs, device=env.device)
    except IndexError: return torch.zeros(env.num_envs, device=env.device)
    y_pos_1 = env.scene["robot"].data.body_pos_w[:, foot_indices[0], 1]
    y_pos_2 = env.scene["robot"].data.body_pos_w[:, foot_indices[1], 1]
    error = torch.clamp(torch.abs(y_pos_1 - y_pos_2) - 0.25, min=0.0) 
    return torch.square(error)

def feet_movement_penalty_custom(env):
    try: 
        foot_indices = env.scene["robot"].find_bodies(".*_ankle_roll_link")[0]
        if len(foot_indices) == 0: return torch.zeros(env.num_envs, device=env.device)
    except IndexError: 
        return torch.zeros(env.num_envs, device=env.device)
    
    feet_vel = env.scene["robot"].data.body_lin_vel_w[:, foot_indices, :]
    return torch.sum(torch.square(feet_vel), dim=(1, 2))

def symmetry_penalty(env):
    joint_pos = env.scene["robot"].data.joint_pos
    joint_names = env.scene["robot"].joint_names
    
    pairs = [
        ("left_hip_pitch", "right_hip_pitch"),
        ("left_knee", "right_knee"),
        ("left_ankle_pitch", "right_ankle_pitch"),
        ("left_shoulder_pitch", "right_shoulder_pitch"),
        ("left_elbow_pitch", "right_elbow_pitch")
    ]
    
    penalty = torch.zeros(env.num_envs, device=env.device)
    for l_name, r_name in pairs:
        l_idx = [i for i, n in enumerate(joint_names) if l_name in n]
        r_idx = [i for i, n in enumerate(joint_names) if r_name in n]
        if l_idx and r_idx:
            diff = joint_pos[:, l_idx[0]] - joint_pos[:, r_idx[0]]
            penalty += torch.square(diff)
            
    return penalty

def torso_pitch_penalty(env):
    projected_gravity = env.scene["robot"].data.projected_gravity_b
    pitch_error = torch.square(projected_gravity[:, 0]) 
    return pitch_error


# ----------------------------------------------------------
# [Environment Configuration]
# ----------------------------------------------------------
@configclass
class G1HostEnvCfg(G1RoughEnvCfg):
    phase: int = 0  # 외부 play.py에서 주입받을 기본값

    def __post_init__(self):
        super().__post_init__()
        
        # [1] 기본 환경 설정 (공통)
        self.scene.terrain = TerrainImporterCfg(prim_path="/World/ground", terrain_type="plane", collision_group=-1)
        self.curriculum.terrain_levels = None 
        self.episode_length_s = 20.0  # 안정성을 위해 에피소드 길이 연장
        
        # [2] 초기화 상태 (가장 범용적인 Phase 1(L-Sit) 기준으로 통일)
        # play.py에서 필요시 강제로 set_root_state를 할 것이므로, 여기선 '안전한' 중간 자세를 택합니다.
        self.scene.robot.init_state.pos = (0.0, 0.0, 0.4) 
        self.scene.robot.init_state.rot = (1.0, 0.0, 0.0, 0.0) 
        self.scene.robot.init_state.joint_pos = {".*": 0.0}

        # [3] 이벤트 설정 (통합 및 간소화)
        self.events.reset_base.params["pose_range"] = {"x": (-0.02, 0.02), "y": (-0.02, 0.02), "yaw": (-0.05, 0.05)}
        self.events.reset_base.params["velocity_range"] = {".*": (0.0, 0.0)}
        self.events.reset_robot_joints = EventTerm(
            func=mdp_std.reset_joints_by_offset,
            mode="reset",
            params={
                "asset_cfg": SceneEntityCfg("robot", joint_names=".*"), 
                "position_range": (-0.05, 0.05),
                "velocity_range": (0.0, 0.0) 
            },
        )

        # [4] 액추에이터 게인 강화 (기립 지원)
        self.scene.robot.actuators["legs"] = ImplicitActuatorCfg(
            joint_names_expr=[".*_hip_.*", ".*_knee_.*", ".*_ankle_.*", "torso_.*"],
            stiffness=200.0, damping=30.0, effort_limit=200.0, # Stiffness 상향
        )
        self.scene.robot.actuators["arms"] = ImplicitActuatorCfg(
            joint_names_expr=[".*_shoulder_.*", ".*_elbow_.*"], 
            stiffness=300.0, damping=40.0, effort_limit=300.0, 
        )

        # [5] 보상 및 종료 조건 (Compact 전략)
        # Phase별로 보상을 나누지 않고, 모든 페이즈에서 중요한 핵심 보상만 남깁니다.
        # 구체적인 자세 제어는 play.py의 Policy가 담당합니다.
        self.terminations.base_contact = None
        self.terminations.fall = TermTerm(func=check_early_fall, time_out=False)

        self.rewards.termination_penalty = RewTerm(func=mdp_std.is_terminated, weight=-200.0)
        self.rewards.alive = RewTerm(func=mdp_std.is_alive, weight=10.0)
        
        # 정적 페널티 (에너지 효율 및 관절 보호)
        self.rewards.action_rate = RewTerm(func=mdp_std.action_rate_l2, weight=-0.1)
        self.rewards.dof_torques = RewTerm(func=mdp_std.joint_torques_l2, weight=-0.0001)

        # [핵심] 외부 play.py에서 phase를 실시간으로 바꿀 수 있도록 속성만 남겨둡니다.
        print(f"✅ G1HostEnvCfg Loaded: Dynamic Phase Control Ready.")   