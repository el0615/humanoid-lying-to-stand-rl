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
# ==========================================================
PHASE = 0
# ==========================================================


# ----------------------------------------------------------
# [Helper Functions] 공통 및 Phase 별 보상 함수들
# (이전과 동일하므로 생략 없이 원본 그대로 유지)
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
    root_vel = env.scene["robot"].data.root_lin_vel_w
    return torch.sum(torch.square(root_vel[:, :2]), dim=-1)

# --- [PHASE 0 전용 함수] ---
def phase0_target_pose_reward(env):
    joint_pos = env.scene["robot"].data.joint_pos
    joint_names = env.scene["robot"].joint_names
    
    target_dict = {
        "left_hip_pitch_joint": -1.5931, "right_hip_pitch_joint": -1.5844,
        "torso_joint": -0.0217, "left_hip_roll_joint": -0.0296, "right_hip_roll_joint": -0.0056,
        "left_shoulder_pitch_joint": 1.2028, "right_shoulder_pitch_joint": 1.2175,
        "left_hip_yaw_joint": -0.0169, "right_hip_yaw_joint": 0.0033,
        "left_shoulder_roll_joint": -0.0132, "right_shoulder_roll_joint": -0.0072,
        "left_knee_joint": -0.0764, "right_knee_joint": -0.0741,
        "left_shoulder_yaw_joint": -0.0112, "right_shoulder_yaw_joint": 0.0418,
        "left_ankle_pitch_joint": -0.0315, "right_ankle_pitch_joint": -0.0672,
        "left_elbow_pitch_joint": 0.7955, "right_elbow_pitch_joint": 0.8025,
        "left_ankle_roll_joint": -0.0068, "right_ankle_roll_joint": 0.0240,
        "left_elbow_roll_joint": -0.0194, "right_elbow_roll_joint": 0.0660,
        "left_five_joint": -0.0157, "left_three_joint": 0.1345, "left_zero_joint": 0.0129,
        "right_five_joint": 0.0025, "right_three_joint": -0.1198, "right_zero_joint": 0.0583,
        "left_six_joint": 0.0000, "left_four_joint": 0.5953, "left_one_joint": 0.0132,
        "right_six_joint": 0.0174, "right_four_joint": -0.0102, "right_one_joint": 0.0120,
        "left_two_joint": 0.0064, "right_two_joint": -0.0225,
    }
    
    error = torch.zeros(env.num_envs, device=env.device)
    for keyword, target_angle in target_dict.items():
        indices = [i for i, n in enumerate(joint_names) if keyword in n]
        if indices:
            diff = joint_pos[:, indices] - target_angle
            error += torch.sum(torch.square(diff), dim=-1)
            
    return torch.exp(-error * 0.1) 

def phase0_feet_down_penalty(env):
    try: 
        foot_indices = env.scene["robot"].find_bodies(".*_ankle_roll_link")[0]
        if len(foot_indices) == 0: return torch.zeros(env.num_envs, device=env.device)
    except IndexError: 
        return torch.zeros(env.num_envs, device=env.device)
    
    feet_z = env.scene["robot"].data.body_pos_w[:, foot_indices, 2]
    error = torch.sum(torch.square(torch.clamp(feet_z - 0.1, min=0.0)), dim=-1)
    return error 

def phase0_straight_knee_reward(env):
    joint_pos = env.scene["robot"].data.joint_pos
    joint_names = env.scene["robot"].joint_names
    knee_indices = [i for i, n in enumerate(joint_names) if "knee" in n]
    if not knee_indices: return torch.ones(env.num_envs, device=env.device)
    
    knee_error = torch.sum(torch.square(joint_pos[:, knee_indices]), dim=-1)
    return torch.exp(-knee_error * 20.0)

def phase0_butt_down_penalty(env):
    root_z = env.scene["robot"].data.root_pos_w[:, 2]
    error = torch.square(torch.clamp(root_z - 0.25, min=0.0))
    return error

def phase0_torso_straight_penalty(env):
    joint_pos = env.scene["robot"].data.joint_pos
    joint_names = env.scene["robot"].joint_names
    torso_indices = [i for i, n in enumerate(joint_names) if "torso" in n]
    if not torso_indices: return torch.zeros(env.num_envs, device=env.device)
    return torch.sum(torch.square(joint_pos[:, torso_indices]), dim=-1)

def phase0_upper_body_up_reward(env):
    projected_gravity = env.scene["robot"].data.projected_gravity_b
    upright_error = torch.square(projected_gravity[:, 2] + 1.0)
    return torch.exp(-upright_error * 10.0)

# --- [PHASE 1 전용 함수] ---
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
        "torso_joint": 0.0, "hip_pitch": -2.3, "knee": 2.5, "ankle_pitch": -0.6,
        "ankle_roll": 0.0, "hip_roll": 0.0, "hip_yaw": 0.0, "shoulder_pitch": 1.2,
        "shoulder_roll": 0.0, "shoulder_yaw": 0.0, "elbow_pitch": 0.8       
    }
    
    error = torch.zeros(env.num_envs, device=env.device)
    for keyword, target_angle in target_dict.items():
        indices = [i for i, n in enumerate(joint_names) if keyword in n]
        if indices:
            diff = joint_pos[:, indices] - target_angle
            error += torch.sum(torch.square(diff), dim=-1)
            
    return torch.exp(-error * 0.05)

def freeze_arms_penalty(env):
    joint_pos = env.scene["robot"].data.joint_pos
    joint_names = env.scene["robot"].joint_names
    
    target_dict = {
        "shoulder_pitch": 1.2, "elbow_pitch": 0.8       
    }
    
    penalty = torch.zeros(env.num_envs, device=env.device)
    for keyword, target_angle in target_dict.items():
        indices = [i for i, n in enumerate(joint_names) if keyword in n]
        if indices:
            diff = joint_pos[:, indices] - target_angle
            penalty += torch.sum(torch.square(diff), dim=-1)
            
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
        if indices:
            diff = joint_pos[:, indices] - target_angle
            error += torch.sum(torch.square(diff), dim=-1)
    return torch.exp(-error * 5.0)  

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

# 🌟 [Action 주입]
def inject_phase0_actions(env, env_ids):
    """🚨 [PHASE 1 마법의 열쇠] 리셋 시 페이즈 0의 마지막 근육 힘(Action) 기억을 주입"""
    target_action_dict = {
        "left_hip_pitch_joint": -4.7982, "right_hip_pitch_joint": -4.7239,
        "left_shoulder_pitch_joint": 3.6295, "right_shoulder_pitch_joint": 3.6389,
        "left_knee_joint": 0.1191, "right_knee_joint": 0.1119,
        "right_ankle_pitch_joint": -0.1217, "left_elbow_pitch_joint": 2.3026,
        "right_elbow_pitch_joint": 2.3016, "right_ankle_roll_joint": 0.1262,
        "right_elbow_roll_joint": 0.2034, "left_three_joint": 0.3969,
        "right_three_joint": -0.3606, "right_zero_joint": 0.1537,
        "left_six_joint": -0.2933, "left_four_joint": -0.2693,
        "right_six_joint": 0.3098, "right_four_joint": 0.2975,
        "left_two_joint": 0.3101, "right_two_joint": -0.2951,
    }

    if hasattr(env, "action_manager"):
        injected_actions = torch.zeros((len(env_ids), env.action_manager.total_action_dim), device=env.device)
        
        joint_names = env.scene["robot"].data.joint_names
        for name, val in target_action_dict.items():
            try:
                idx = [i for i, n in enumerate(joint_names) if name in n][0]
                injected_actions[:, idx] = val
            except IndexError:
                pass 

        if hasattr(env.action_manager, "action"):
            env.action_manager.action[env_ids] = injected_actions
        if hasattr(env.action_manager, "prev_action"):
            env.action_manager.prev_action[env_ids] = injected_actions


# ----------------------------------------------------------
# [Environment Configuration]
# ----------------------------------------------------------

@configclass
class G1HostEnvCfg(G1RoughEnvCfg):
    def __post_init__(self):
        super().__post_init__()

        # 🛑 [핵심 수정 1] Observation 노이즈 강제 비활성화 (Play 환경 필수)
        # G1RoughEnvCfg(또는 Base)에서 설정된 관측 노이즈를 끕니다.
        if hasattr(self, "observations") and hasattr(self.observations, "policy"):
            if hasattr(self.observations.policy, "noise"):
                self.observations.policy.noise = None
            if hasattr(self.observations.policy, "add_noise"):
                self.observations.policy.add_noise = False

        self.scene.terrain = TerrainImporterCfg(prim_path="/World/ground", terrain_type="plane", collision_group=-1)
        self.curriculum.terrain_levels = None 
        
        self.episode_length_s = 8.0 

        # ------------------------------------------------------
        # 1. 초기 자세 및 랜덤화 설정 (전부 0.0으로 무력화)
        # ------------------------------------------------------
        if PHASE == 0:
            print(">>> [PHASE 0] INITIALIZING IN LYING DOWN POSITION (ZERO NOISE) <<<")
            self.scene.robot.init_state.pos = (0.0, 0.0, 0.30)  
            self.scene.robot.init_state.rot = (0.7071, 0.0, -0.7071, 0.0) 
            self.scene.robot.init_state.joint_pos = {".*": 0.0}
            
            self.events.reset_base.params["pose_range"] = {"x": (0.0, 0.0), "y": (0.0, 0.0), "yaw": (0.0, 0.0)}
            self.events.reset_base.params["velocity_range"] = {
                "x": (0.0, 0.0), "y": (0.0, 0.0), "z": (0.0, 0.0),
                "roll": (0.0, 0.0), "pitch": (0.0, 0.0), "yaw": (0.0, 0.0)
            }
            self.events.reset_robot_joints = EventTerm(
                func=mdp_std.reset_joints_by_offset,
                mode="reset",
                params={
                    "asset_cfg": SceneEntityCfg("robot", joint_names=".*"), 
                    "position_range": (0.0, 0.0),  
                    "velocity_range": (0.0, 0.0) 
                },
            )

        elif PHASE == 1:
            print(">>> [PHASE 1] INITIALIZING IN L-SIT POSITION (ZERO NOISE) <<<")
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
            
            # 🔥 [수정됨] 몸통 흔들기 및 회전 랜덤화 제거
            self.events.reset_base.params["pose_range"] = {
                "x": (0.0, 0.0), "y": (0.0, 0.0), 
                "yaw": (0.0, 0.0), "pitch": (0.0, 0.0), "roll": (0.0, 0.0)
            }
            # 🔥 [수정됨] 누웠다 일어나는 관성(속도) 제거
            self.events.reset_base.params["velocity_range"] = {
                "x": (0.0, 0.0), "y": (0.0, 0.0), "z": (0.0, 0.0),
                "roll": (0.0, 0.0), "pitch": (0.0, 0.0), "yaw": (0.0, 0.0)
            }
            # 🔥 [수정됨] 관절 위치 오차 및 속도 에러 제거
            self.events.reset_robot_joints = EventTerm(
                func=mdp_std.reset_joints_by_offset,
                mode="reset",
                params={
                    "asset_cfg": SceneEntityCfg("robot", joint_names=".*"), 
                    "position_range": (0.0, 0.0),  
                    "velocity_range": (0.0, 0.0) 
                },
            )

            self.events.inject_actions = EventTerm(
                func=inject_phase0_actions,
                mode="reset",
            )

        elif PHASE == 2:
            print(">>> [PHASE 2] SQUAT PREP -> STAND UP (ZERO NOISE) <<<")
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
                "right_four_joint": 1.2787, "right_one_joint": -0.0001, "left_two_joint": 0.6484, "right_two_joint": -0.8316,      
            }

            self.events.reset_base.params["pose_range"] = {
                "x": (0.0, 0.0), "y": (0.0, 0.0), "z": (0.0, 0.0),
                "yaw": (0.0, 0.0), "pitch": (0.0, 0.0), "roll": (0.0, 0.0)   
            }
            self.events.reset_base.params["velocity_range"] = {
                "x": (0.0, 0.0), "y": (0.0, 0.0), "z": (0.0, 0.0),        
                "roll": (0.0, 0.0), "pitch": (0.0, 0.0), "yaw": (0.0, 0.0)
            }
            self.events.reset_robot_joints = EventTerm(
                func=mdp_std.reset_joints_by_offset,
                mode="reset",
                params={
                    "asset_cfg": SceneEntityCfg("robot", joint_names=".*"), 
                    "position_range": (0.0, 0.0),   
                    "velocity_range": (0.0, 0.0)   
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
        # 3. 공통 종료 조건 및 기본 보상 정리 (유지)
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
        # 4. Phase 별 목표(보상) 분기 (유지)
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
            self.rewards.target_pose = RewTerm(func=phase1_target_pose_reward, weight=150.0) 
            self.rewards.anti_roll = RewTerm(func=anti_roll_reward, weight=30.0)
            self.rewards.flat_feet_penalty = RewTerm(
                func=mdp_std.flat_orientation_l2, 
                weight=-50.0, 
                params={"asset_cfg": SceneEntityCfg("robot", body_names=".*_ankle_roll_link")}
            )
            self.rewards.anti_split = RewTerm(func=anti_split_reward, weight=150.0)
            self.rewards.com_over_feet = RewTerm(func=com_over_feet_reward, weight=20.0)
            self.rewards.alive = RewTerm(func=mdp_std.is_alive, weight=2.0)
            self.rewards.freeze_arms = RewTerm(func=freeze_arms_penalty, weight=-100.0)
            self.rewards.action_rate = RewTerm(func=mdp_std.action_rate_l2, weight=-0.1)     
            self.rewards.dof_torques = RewTerm(func=mdp_std.joint_torques_l2, weight=-0.00005) 
            self.rewards.dof_acc = RewTerm(func=mdp_std.joint_acc_l2, weight=-1.0e-7)
            self.rewards.dof_vel = RewTerm(func=mdp_std.joint_vel_l2, weight=-0.0001)          

        elif PHASE == 2:
            self.rewards.stand_height = RewTerm(func=stand_height_reward, weight=80.0) 
            self.rewards.stand_pose = RewTerm(func=phase2_stand_pose_reward, weight=100.0)
            self.rewards.com_over_feet = RewTerm(func=com_over_feet_reward, weight=50.0)
            self.rewards.anti_twist = RewTerm(func=anti_twist_reward, weight=20.0)
            self.rewards.anti_roll = RewTerm(func=anti_roll_reward, weight=20.0)
            self.rewards.alive = RewTerm(func=mdp_std.is_alive, weight=10.0) 
            self.rewards.anti_split_penalty = RewTerm(func=anti_split_penalty, weight=-80.0)
            self.rewards.feet_distance = RewTerm(func=feet_distance_penalty, weight=-100.0)
            self.rewards.feet_movement_penalty = RewTerm(func=feet_movement_penalty_custom, weight=-1.5)
            self.rewards.symmetry_penalty = RewTerm(func=symmetry_penalty, weight=-50.0)
            self.rewards.torso_pitch_penalty = RewTerm(func=torso_pitch_penalty, weight=-30.0)
            self.rewards.action_l2 = RewTerm(func=mdp_std.action_l2, weight=-0.05)
            self.rewards.action_rate = RewTerm(func=mdp_std.action_rate_l2, weight=-0.5)   
            self.rewards.dof_torques = RewTerm(func=mdp_std.joint_torques_l2, weight=-0.0005) 
            self.rewards.dof_acc = RewTerm(func=mdp_std.joint_acc_l2, weight=-2.5e-7)
            self.rewards.dof_vel = RewTerm(func=mdp_std.joint_vel_l2, weight=-0.001)