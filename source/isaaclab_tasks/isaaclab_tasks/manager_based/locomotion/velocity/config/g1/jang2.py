# Copyright (c) 2022-2024, The Isaac Lab Project Developers.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

from isaaclab.utils import configclass
from isaaclab.managers import SceneEntityCfg, RewardTermCfg as RewTerm, TerminationTermCfg as TermTerm
from isaaclab.terrains import TerrainImporterCfg
from isaaclab.actuators import ImplicitActuatorCfg 

from .rough_env_cfg import G1RoughEnvCfg
import isaaclab.envs.mdp as mdp_std
from . import mdp 
import torch

# ==========================================================
# 🎚️ [CONTROL PANEL] PHASE 0: WAKE UP (누운 상태에서 쭈그려 앉기)
# ==========================================================
PHASE = 0
# ==========================================================

# ----------------------------------------------------------
# [Helper Functions]
# ----------------------------------------------------------

def heel_tuck_reward(env):
    """(기본) 발을 엉덩이 쪽으로 당기기"""
    root_pos = env.scene["robot"].data.root_pos_w
    try:
        foot_indices = env.scene["robot"].find_bodies(".*_ankle_roll_link")[0]
    except IndexError:
        return torch.zeros_like(root_pos[:, 0])
    foot_pos = env.scene["robot"].data.body_pos_w[:, foot_indices]
    root_x = root_pos[:, 0].unsqueeze(1)
    foot_x = foot_pos[..., 0]
    distance_x = torch.abs(root_x - foot_x)
    return torch.mean(torch.exp(-distance_x * 3.0), dim=-1)

# 🚨 [유지] 몸통 틀어짐 방지 & 정면 응시
def face_forward_reward(env):
    """머리와 골반의 Y좌표를 강제로 일치시켜 대각선으로 일어나는 꼼수 차단"""
    root_pos = env.scene["robot"].data.root_pos_w
    try:
        head_indices = env.scene["robot"].find_bodies(".*head.*")[0]
    except IndexError:
        return torch.zeros(env.num_envs, device=env.device)
    
    head_pos = env.scene["robot"].data.body_pos_w[:, head_indices].squeeze(1)
    
    y_error = torch.square(head_pos[:, 1] - root_pos[:, 1])
    return torch.exp(-y_error * 40.0)

def anti_roll_reward(env):
    projected_gravity = env.scene["robot"].data.projected_gravity_b
    roll_error = torch.square(projected_gravity[:, 1])
    return torch.exp(-roll_error * 30.0)

def anti_split_reward(env):
    joint_pos = env.scene["robot"].data.joint_pos
    joint_names = env.scene["robot"].joint_names
    target_indices = [i for i, n in enumerate(joint_names) if "hip_roll" in n or "hip_yaw" in n]
    if not target_indices:
        return torch.zeros(env.num_envs, device=env.device)
    split_error = torch.sum(torch.square(joint_pos[:, target_indices]), dim=-1)
    return torch.exp(-split_error * 15.0)

def true_crunch_reward(env):
    root_pos = env.scene["robot"].data.root_pos_w
    try:
        head_indices = env.scene["robot"].find_bodies(".*head.*")[0]
    except IndexError:
        return torch.zeros(env.num_envs, device=env.device)
    
    head_pos = env.scene["robot"].data.body_pos_w[:, head_indices].squeeze(1)
    
    butt_on_ground = torch.exp(-torch.abs(root_pos[:, 2] - 0.12) * 15.0)
    head_up = torch.clamp(head_pos[:, 2] - root_pos[:, 2], min=0.0)
    head_forward = torch.clamp(root_pos[:, 0] - head_pos[:, 0] + 0.15, min=0.0)
    
    return butt_on_ground * head_up * head_forward * 20.0

def head_to_knee_reward(env):
    try:
        head_indices = env.scene["robot"].find_bodies(".*head.*")[0]
        knee_indices = env.scene["robot"].find_bodies(".*_knee_.*")[0]
    except IndexError:
        return torch.zeros(env.num_envs, device=env.device)
    
    head_pos = env.scene["robot"].data.body_pos_w[:, head_indices].squeeze(1)
    knee_pos = torch.mean(env.scene["robot"].data.body_pos_w[:, knee_indices], dim=1)
    distance = torch.norm(head_pos - knee_pos, dim=-1)
    
    return torch.exp(-distance * 5.0)

def check_fall_underground(env):
    return env.scene["robot"].data.root_pos_w[:, 2] < -0.2

@configclass
class G1HostEnvCfg(G1RoughEnvCfg):
    def __post_init__(self):
        super().__post_init__()

        # ------------------------------------------------------
        # 1. 환경 설정
        # ------------------------------------------------------
        self.scene.terrain = TerrainImporterCfg(
            prim_path="/World/ground",
            terrain_type="plane",
            collision_group=-1,
        )
        self.curriculum.terrain_levels = None 

        if PHASE == 0:
            print(">>> INITIALIZING IN SUPINE POSITION (하늘 보고 눕기) <<<")
            self.scene.robot.init_state.pos = (0.0, 0.0, 0.15) 
            self.scene.robot.init_state.rot = (0.7071, 0.0, -0.7071, 0.0) 
            self.scene.robot.init_state.joint_pos = {
                ".*": 0.0 
            }
        else:
            self.scene.robot.init_state.pos = (0.0, 0.0, 0.28)
            self.scene.robot.init_state.rot = (1.0, 0.0, 0.0, 0.0) 
            self.scene.robot.init_state.joint_pos = {
                "torso_joint": 0.0, 
                ".*_shoulder_pitch_joint": -0.5, 
                ".*_elbow_pitch_joint": 0.2,     
                ".*_hip_pitch_joint": -1.8,      
                ".*_knee_joint": 2.3,            
                ".*_ankle_pitch_joint": -0.4     
            }

        self.events.reset_base.params["pose_range"] = {
            "x": (-0.05, 0.05), "y": (-0.05, 0.05), "yaw": (-0.05, 0.05)
        }
        self.events.reset_base.params["velocity_range"] = {
            "x": (0.0, 0.0), "y": (0.0, 0.0), "z": (0.0, 0.0),
            "roll": (0.0, 0.0), "pitch": (0.0, 0.0), "yaw": (0.0, 0.0)
        }

        self.actions.joint_pos.joint_names = [".*"]
        self.actions.joint_pos.scale = 0.35 

        self.scene.robot.actuators["legs"] = ImplicitActuatorCfg(
            joint_names_expr=[".*_hip_.*", ".*_knee_.*", ".*_ankle_.*", "torso_.*"],
            stiffness=120.0, damping=10.0, 
        )
        self.scene.robot.actuators["arms"] = ImplicitActuatorCfg(
            joint_names_expr=[".*_shoulder_.*", ".*_elbow_.*"],
            stiffness=150.0, damping=10.0, effort_limit=200.0, 
        )
        self.scene.robot.actuators["hands"] = ImplicitActuatorCfg(
            joint_names_expr=[".*_(zero|one|two|three|four|five|six)_joint"],
            stiffness=40.0, damping=2.0, effort_limit=20.0,
        )

        self.terminations.base_contact = None 
        self.terminations.fall_underground = TermTerm(func=check_fall_underground, time_out=False)

        # ==========================================================
        # 🎯 공통 보상 시스템
        # ==========================================================
        self.rewards.joint_pos_limits = RewTerm(func=mdp_std.joint_pos_limits, weight=-50.0) 
        self.rewards.termination_penalty = RewTerm(func=mdp_std.is_terminated, weight=-200.0)

        # ------------------------------------------------------
        # PHASE LOGIC
        # ------------------------------------------------------
        if PHASE == 0:
            print(f">>> [PHASE 0] FACE FORWARD ONLY (Reverted strict leg constraints) <<<")
            
            # 불필요한 보상 제거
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
            self.rewards.elbow_push = None
            self.rewards.rear_hand = None
            self.rewards.squat_legs = None # 복잡한 다리 조건 제거!
            
            # 🚨 [신규] 몸통 정면 유지
            self.rewards.face_forward = RewTerm(func=face_forward_reward, weight=25.0)
            
            # 기존 핵심 보상 (상체 세우기 + 발 당기기)
            self.rewards.head_to_knee = RewTerm(func=head_to_knee_reward, weight=50.0)
            self.rewards.true_crunch = RewTerm(func=true_crunch_reward, weight=15.0)
            self.rewards.heel_tuck = RewTerm(func=heel_tuck_reward, weight=15.0) # 기본 다리 당기기 원상복구
            
            # 구르기/다리벌리기 방지
            self.rewards.anti_roll = RewTerm(func=anti_roll_reward, weight=25.0)
            self.rewards.anti_split = RewTerm(func=anti_split_reward, weight=15.0)
            
            self.rewards.alive = RewTerm(func=mdp_std.is_alive, weight=2.0)
            self.rewards.action_rate = RewTerm(func=mdp_std.action_rate_l2, weight=-0.05)