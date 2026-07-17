# ==========================================================
# Copyright (c) 2022-2024, The Isaac Lab Project Developers.
# All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
# ==========================================================

from isaaclab.utils import configclass
from isaaclab.managers import SceneEntityCfg, RewardTermCfg as RewTerm, TerminationTermCfg as TermTerm, EventTermCfg as EventTerm
from isaaclab.terrains import TerrainImporterCfg
from isaaclab.actuators import ImplicitActuatorCfg 

from .rough_env_cfg import G1RoughEnvCfg
import isaaclab.envs.mdp as mdp_std
from . import mdp 
import torch

# ==========================================================
# 🎚️ [CONTROL PANEL] PHASE 설정
# 0: LYING DOWN -> L-SIT (바닥에 누운 상태에서 상체 일으켜 앉기)
# 1: L-SIT -> SQUAT PREP (L-SIT에서 무릎 당겨 스쿼트 준비 자세로)
# 2: SQUAT PREP -> STAND UP (스쿼트 일어서기!)
#==========================================================
PHASE = 0
#==========================================================


# ----------------------------------------------------------
# [Helper Functions] 공통 및 Phase 별 보상 함수들
# ----------------------------------------------------------

def check_early_fall(env):
    return env.scene["robot"].data.root_pos_w[:, 2] < 0.15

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
    def __post_init__(self):
        super().__post_init__()

        self.scene.terrain = TerrainImporterCfg(prim_path="/World/ground", terrain_type="plane", collision_group=-1)
        self.curriculum.terrain_levels = None 
        
        self.episode_length_s = 8.0 

        # ------------------------------------------------------
        # 1. 초기 자세 및 랜덤화 설정 (PHASE 분기)
        # ------------------------------------------------------
        if PHASE == 0:
            print(">>> [PHASE 0] INITIALIZING IN LYING DOWN POSITION <<<")
            self.scene.robot.init_state.pos = (0.0, 0.0, 0.30)  
            self.scene.robot.init_state.rot = (0.7071, 0.0, -0.7071, 0.0) 
            self.scene.robot.init_state.joint_pos = {
                ".*": 0.0,
            }
            
            self.events.reset_base.params["pose_range"] = {"x": (-0.05, 0.05), "y": (-0.05, 0.05), "yaw": (-0.05, 0.05)}
            self.events.reset_base.params["velocity_range"] = {
                "x": (0.0, 0.0), "y": (0.0, 0.0), "z": (0.0, 0.0),
                "roll": (0.0, 0.0), "pitch": (0.0, 0.0), "yaw": (0.0, 0.0)
            }
            self.events.reset_robot_joints = EventTerm(
                func=mdp_std.reset_joints_by_offset,
                mode="reset",
                params={
                    "asset_cfg": SceneEntityCfg("robot", joint_names=".*"), 
                    "position_range": (-0.05, 0.05),  
                    "velocity_range": (0.0, 0.0) 
                },
            )

        elif PHASE == 1:
            print(">>> [PHASE 1] INITIALIZING IN L-SIT POSITION <<<")
            self.scene.robot.init_state.pos = (0.0787, 0.0638, 0.1518)  
            self.scene.robot.init_state.rot = (0.9993, -0.0013, 0.0253, 0.0263) 
            self.scene.robot.init_state.joint_pos = {
                "left_hip_pitch_joint": -1.6461, "right_hip_pitch_joint": -1.6426, "torso_joint": -0.0016,
                "left_hip_roll_joint": 0.0023, "right_hip_roll_joint": -0.0047, "left_shoulder_pitch_joint": 1.2600,
                "right_shoulder_pitch_joint": 1.2607, "left_hip_yaw_joint": -0.0022, "right_hip_yaw_joint": -0.0006,
                "left_shoulder_roll_joint": -0.0137, "right_shoulder_roll_joint": -0.0256, "left_knee_joint": 0.0003,
                "right_knee_joint": 0.0003, "left_shoulder_yaw_joint": 0.0016, "right_shoulder_yaw_joint": 0.0313,
                "left_ankle_pitch_joint": -0.0311, "right_ankle_pitch_joint": -0.0820, "left_elbow_pitch_joint": 0.8224,
                "right_elbow_pitch_joint": 0.8221, "left_ankle_roll_joint": -0.0017, "right_ankle_roll_joint": 0.0235,
                "left_elbow_roll_joint": -0.0281, "right_elbow_roll_joint": 0.0737, "left_five_joint": -0.0205,
                "left_three_joint": 0.1283, "left_zero_joint": 0.0112, "right_five_joint": 0.0055,
                "right_three_joint": -0.1205, "right_zero_joint": 0.0528, "left_six_joint": -0.1039,
                "left_four_joint": -0.0938, "left_one_joint": 0.0168, "right_six_joint": 0.1083,
                "right_four_joint": 0.1036, "right_one_joint": 0.0128, "left_two_joint": 0.1080, "right_two_joint": -0.1081,
            }
            
            # self.events.reset_base.params["pose_range"] = {
            #     "x": (-0.1, 0.1), "y": (-0.1, 0.1), 
            #     "yaw": (-0.1, 0.1), "pitch": (-0.1, 0.1), "roll": (-0.1, 0.1)
            # }
            # self.events.reset_base.params["velocity_range"] = {
            #     "x": (-0.2, 0.2), "y": (-0.2, 0.2), "z": (-0.1, 0.1),
            #     "roll": (-0.2, 0.2), "pitch": (-0.2, 0.2), "yaw": (-0.2, 0.2)
            # }
            # self.events.reset_robot_joints = EventTerm(
            #     func=mdp_std.reset_joints_by_offset,
            #     mode="reset",
            #     params={
            #         "asset_cfg": SceneEntityCfg("robot", joint_names=".*"), 
            #         "position_range": (-0.2, 0.2),  
            #         "velocity_range": (-0.5, 0.5) 
            #     },
            # )
        # 수정된 Event 설정 5.12 l
            # Base의 위치/회전 오차를 줄여 지면과의 충돌 버그를 방지합니다.
            self.events.reset_base.params["pose_range"] = {
                "x": (-0.02, 0.02), "y": (-0.02, 0.02), 
                "yaw": (-0.05, 0.05), "pitch": (-0.02, 0.02), "roll": (-0.02, 0.02)
            }
            self.events.reset_base.params["velocity_range"] = {
                "x": (0.0, 0.0), "y": (0.0, 0.0), "z": (0.0, 0.0),
                "roll": (0.0, 0.0), "pitch": (0.0, 0.0), "yaw": (0.0, 0.0)
            }

            # 관절 오차 범위를 대폭 축소 (0.2 -> 0.05)
            # 초기 자세가 엉키지 않도록 '정렬된 누운 자세'에서 시작하게 합니다.
            self.events.reset_robot_joints = EventTerm(
                func=mdp_std.reset_joints_by_offset,
                mode="reset",
                params={
                    "asset_cfg": SceneEntityCfg("robot", joint_names=".*"), 
                    "position_range": (-0.05, 0.05), # 노이즈를 줄여 안정적 시작 유도
                    "velocity_range": (0.0, 0.0)    # 초기 속도는 0으로 설정
                },
            )


        elif PHASE == 2:
            print(">>> [PHASE 2] SQUAT PREP (Support) -> STAND UP <<<")
            self.scene.robot.init_state.pos = (0.0974, 0.0525, 0.2547) 
            self.scene.robot.init_state.rot = (0.9956, 0.0007, 0.0908, -0.0227) 
            self.scene.robot.init_state.joint_pos = {
                "left_hip_pitch_joint": -2.0061, "right_hip_pitch_joint": -1.9837, "torso_joint": 0.0286,
                "left_hip_roll_joint": 0.0019, "right_hip_roll_joint": -0.0007, "left_shoulder_pitch_joint": 1.1998,
                "right_shoulder_pitch_joint": 1.1990, "left_hip_yaw_joint": -0.0026, "right_hip_yaw_joint": 0.0008,
                "left_shoulder_roll_joint": -0.0028, "right_shoulder_roll_joint": 0.0090, "left_knee_joint": 2.3925,
                "right_knee_joint": 2.3982, "left_shoulder_yaw_joint": -0.0030, "right_shoulder_yaw_joint": -0.0027,
                "left_ankle_pitch_joint": -0.5679, "right_ankle_pitch_joint": -0.5960, "left_elbow_pitch_joint": 0.8019,
                "right_elbow_pitch_joint": 0.7966, "left_ankle_roll_joint": 0.0011, "right_ankle_roll_joint": 0.0028,
                "left_elbow_roll_joint": -1.3989, "right_elbow_roll_joint": 1.7088, "left_five_joint": -1.4367,
                "left_three_joint": -1.2527, "left_zero_joint": -0.0531, "right_five_joint": 1.5047,
                "right_three_joint": 1.5224, "right_zero_joint": -0.2194, "left_six_joint": -1.2181,
                "left_four_joint": -1.5174, "left_one_joint": -0.2185, "right_six_joint": 1.4099,
                "right_four_joint": 1.2787, "right_one_joint": -0.0001, "left_two_joint": 0.6484,
                "right_two_joint": -0.8316,     
            }

            self.events.reset_base.params["pose_range"] = {
                "x": (-0.05, 0.05), "y": (-0.05, 0.05), "z": (-0.03, 0.03),
                "yaw": (-0.05, 0.05), "pitch": (-0.05, 0.05), "roll": (-0.05, 0.05)   
            }
            self.events.reset_base.params["velocity_range"] = {
                "x": (-0.1, 0.1), "y": (-0.1, 0.1), "z": (0.0, 0.0),        
                "roll": (-0.1, 0.1), "pitch": (-0.1, 0.1), "yaw": (-0.1, 0.1)
            }
            self.events.reset_robot_joints = EventTerm(
                func=mdp_std.reset_joints_by_offset,
                mode="reset",
                params={
                    "asset_cfg": SceneEntityCfg("robot", joint_names=".*"), 
                    "position_range": (-0.05, 0.05),   
                    "velocity_range": (-0.1, 0.1)   
                },
            )

        # ------------------------------------------------------
        # 2. 액션 스케일 통일 및 모터 세팅
        # ------------------------------------------------------
        self.actions.joint_pos.joint_names = [".*"]
        self.actions.joint_pos.scale = {".*": 0.35} 

        self.scene.robot.actuators["legs"] = ImplicitActuatorCfg(
            joint_names_expr=[".*_hip_.*", ".*_knee_.*", ".*_ankle_.*", "torso_.*"],
            stiffness=150.0, damping=25.0, effort_limit=150.0, 
        )
        self.scene.robot.actuators["arms"] = ImplicitActuatorCfg(
            joint_names_expr=[".*_shoulder_.*", ".*_elbow_.*"], 
            stiffness=400.0, damping=50.0, effort_limit=400.0, 
        )
        self.scene.robot.actuators["hands"] = ImplicitActuatorCfg(
            joint_names_expr=[".*_(zero|one|two|three|four|five|six)_joint"],
            stiffness=40.0, damping=2.0, effort_limit=20.0,
        )

        # ------------------------------------------------------
        # 3. 공통 종료 조건 및 기본 보상 정리
        # ------------------------------------------------------
        self.terminations.base_contact = None 
        
        if PHASE == 0:
            self.terminations.fall = None
        else:
            self.terminations.fall = TermTerm(func=check_early_fall, time_out=False)

        self.rewards.joint_pos_limits = RewTerm(func=mdp_std.joint_pos_limits, weight=-50.0) 
        self.rewards.termination_penalty = RewTerm(func=mdp_std.is_terminated, weight=-200.0)

        self.rewards.track_lin_vel_xy_exp = None
        self.rewards.track_ang_vel_z_exp = None
        self.rewards.feet_air_time = None
        self.rewards.ang_vel_xy_l2 = None
        self.rewards.flat_orientation_l2 = None
        self.rewards.flat_orientation = None
        self.rewards.joint_deviation_hip = None
        self.rewards.joint_deviation_arms = None
        self.rewards.joint_deviation_torso = None
        self.rewards.joint_deviation_fingers = None
        self.rewards.human_posture = None

        # ------------------------------------------------------
        # 🌟 4. Phase 별 목표(보상) 분기
        # ------------------------------------------------------
        if PHASE == 0:
            self.rewards.target_pose = RewTerm(func=phase0_target_pose_reward, weight=150.0)
            self.rewards.feet_down_penalty = RewTerm(func=phase0_feet_down_penalty, weight=-500.0)
            self.rewards.straight_knee = RewTerm(func=phase0_straight_knee_reward, weight=100.0)
            self.rewards.butt_down_penalty = RewTerm(func=phase0_butt_down_penalty, weight=-500.0)
            self.rewards.torso_straight_penalty = RewTerm(func=phase0_torso_straight_penalty, weight=-100.0)
            self.rewards.anti_split_penalty = RewTerm(func=anti_split_penalty, weight=-200.0)
            self.rewards.root_xy_movement_penalty = RewTerm(func=root_xy_movement_penalty, weight=-30.0)
            self.rewards.upper_body_up = RewTerm(func=phase0_upper_body_up_reward, weight=100.0)
            self.rewards.anti_roll = RewTerm(func=anti_roll_reward, weight=30.0)
            self.rewards.alive = RewTerm(func=mdp_std.is_alive, weight=10.0)
            
            self.rewards.action_rate = RewTerm(func=mdp_std.action_rate_l2, weight=-0.2)     
            self.rewards.dof_torques = RewTerm(func=mdp_std.joint_torques_l2, weight=-0.0002) 
            self.rewards.dof_acc = RewTerm(func=mdp_std.joint_acc_l2, weight=-1.5e-7)
            self.rewards.dof_vel = RewTerm(func=mdp_std.joint_vel_l2, weight=-0.0003)         

        elif PHASE == 1:
            self.rewards.maintain_posture = RewTerm(func=posture_maintenance_reward, weight=40.0)
            self.rewards.target_pose = RewTerm(func=phase1_target_pose_reward, weight=80.0) 
            self.rewards.anti_roll = RewTerm(func=anti_roll_reward, weight=30.0)
            
            self.rewards.flat_feet_penalty = RewTerm(
                func=mdp_std.flat_orientation_l2, 
                weight=-50.0, 
                params={"asset_cfg": SceneEntityCfg("robot", body_names=".*_ankle_roll_link")}
            )
            
            self.rewards.anti_split = RewTerm(func=anti_split_reward, weight=150.0)
            self.rewards.com_over_feet = RewTerm(func=com_over_feet_reward, weight=100.0)
            self.rewards.alive = RewTerm(func=mdp_std.is_alive, weight=2.0)
            self.rewards.freeze_arms = RewTerm(func=freeze_arms_penalty, weight=-100.0)

            self.rewards.action_rate = RewTerm(func=mdp_std.action_rate_l2, weight=-0.5)     
            self.rewards.dof_torques = RewTerm(func=mdp_std.joint_torques_l2, weight=-0.00005) 
            self.rewards.dof_acc = RewTerm(func=mdp_std.joint_acc_l2, weight=-1.0e-7)
            self.rewards.dof_vel = RewTerm(func=mdp_std.joint_vel_l2, weight=-0.0001)         

        elif PHASE == 2:
            self.rewards.stand_height = RewTerm(func=stand_height_reward, weight=400.0) 
            self.rewards.stand_pose = RewTerm(func=phase2_stand_pose_reward, weight=120.0)
            self.rewards.com_over_feet = RewTerm(func=com_over_feet_reward, weight=120.0)
            self.rewards.anti_twist = RewTerm(func=anti_twist_reward, weight=20.0)
            self.rewards.anti_roll = RewTerm(func=anti_roll_reward, weight=20.0)
            self.rewards.alive = RewTerm(func=mdp_std.is_alive, weight=10.0) 
            
            self.rewards.anti_split_penalty = RewTerm(func=anti_split_penalty, weight=-80.0)
            self.rewards.feet_distance = RewTerm(func=feet_distance_penalty, weight=-100.0)
            self.rewards.feet_stagger_penalty = RewTerm(func=feet_stagger_penalty, weight=-150.0)
            self.rewards.feet_movement_penalty = RewTerm(func=feet_movement_penalty_custom, weight=-1.5)
            
            self.rewards.symmetry_penalty = RewTerm(func=symmetry_penalty, weight=-100.0)
            self.rewards.torso_pitch_penalty = RewTerm(func=torso_pitch_penalty, weight=-5.0)
            self.rewards.root_xy_movement_penalty = RewTerm(func=root_xy_movement_penalty, weight=-20.0)
            
            self.rewards.action_l2 = RewTerm(func=mdp_std.action_l2, weight=-0.05)
            
            # 🔥 [수정 포인트] 일어서는 동안의 움직임과 힘에 대한 페널티를 반토막 냈습니다!
            self.rewards.action_rate = RewTerm(func=mdp_std.action_rate_l2, weight=-1.0)   
            self.rewards.dof_torques = RewTerm(func=mdp_std.joint_torques_l2, weight=-0.0002) 
            self.rewards.dof_acc = RewTerm(func=mdp_std.joint_acc_l2, weight=-1.0e-6)
            self.rewards.dof_vel = RewTerm(func=mdp_std.joint_vel_l2, weight=-0.02) 