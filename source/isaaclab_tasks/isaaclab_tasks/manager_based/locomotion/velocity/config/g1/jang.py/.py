# ==========================================================
# Copyright (c) 2022-2024, The Isaac Lab Project Developers.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

from isaaclab.utils import configclass
from isaaclab.managers import SceneEntityCfg, RewardTermCfg as RewTerm, TerminationTermCfg as TermTerm, EventTermCfg as EventTerm
from isaaclab.terrains import TerrainImporterCfg
from isaaclab.actuators import ImplicitActuatorCfg 

from .rough_env_cfg import G1RoughEnvCfg
import isaaclab.envs.mdp as mdp_std
import torch

# ==========================================================
# 🎚️ [CONTROL PANEL] PHASE 0: L-SIT -> SQUAT PREP
# ==========================================================
PHASE = 0
# ----------------------------------------------------------
# [Helper Functions]
# ----------------------------------------------------------

def posture_maintenance_reward(env):
    """엉덩이를 0.28m 높이로 유지하고 상체를 꼿꼿이 유지 (뒤로 넘어지지 않기)"""
    root_pos = env.scene["robot"].data.root_pos_w
    projected_gravity = env.scene["robot"].data.projected_gravity_b
    
    # 🚨 높이 타겟을 0.28로 수정
    butt_error = torch.clamp(torch.abs(root_pos[:, 2] - 0.28) - 0.05, min=0.0)
    butt_score = torch.exp(-butt_error * 20.0)
    
    upright_score = torch.exp(-torch.square(projected_gravity[:, 2] + 1.0) * 5.0)
    
    return butt_score * upright_score

def target_pose_reward(env):
    """기억해둔 PHASE 1 초기 자세를 최종 목표로 설정"""
    joint_pos = env.scene["robot"].data.joint_pos
    joint_names = env.scene["robot"].joint_names
    
    target_dict = {
        # 🚨 하체 타겟을 PHASE 1 시작 자세로 수정
        "hip_pitch": -1.8,      
        "knee": 2.3,            
        "ankle_pitch": -0.4,    
        "ankle_roll": 0.0,      
        
        # 팔은 튼튼한 지지대 역할 유지
        "shoulder_pitch": 1.2,  
        "elbow_pitch": 0.8      
    }
    
    error = torch.zeros(env.num_envs, device=env.device)
    
    for keyword, target_angle in target_dict.items():
        indices = [i for i, n in enumerate(joint_names) if keyword in n]
        if indices:
            diff = joint_pos[:, indices] - target_angle
            error += torch.sum(torch.square(diff), dim=-1)
            
    # 부분 점수 허용 (부드러운 채점)
    return torch.exp(-error * 0.15)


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
            print(">>> INITIALIZING IN L-SIT POSITION (DROPPING FROM MIDAIR) <<<")
            self.scene.robot.init_state.pos = (0.0, 0.0, 0.40) 
            self.scene.robot.init_state.rot = (1.0, 0.0, 0.0, 0.0) 
            
            # 🌟 팔 자세 원상복구 (단단한 지지대)
            self.scene.robot.init_state.joint_pos = {
                "torso_.*": 0.0,
                ".*_shoulder_pitch_joint": 1.2,   
                ".*_shoulder_roll_joint": 0.2,    
                ".*_shoulder_yaw_joint": 0.0,
                ".*_elbow_pitch_joint": 0.8,      
                ".*_elbow_roll_joint": 0.0,        
                ".*_hip_roll_.*": 0.0,
                ".*_hip_yaw_.*": 0.0,
                ".*_hip_pitch_joint": -1.57,      
                ".*_knee_joint": 0.0,              
                ".*_ankle_.*": 0.0,
                ".*_(zero|one|two|three|four|five|six)_joint": 0.0,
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
        
        if PHASE == 0:
            self.actions.joint_pos.scale = {
                # 하체의 가동 범위를 대폭 늘려 다리를 쫙 당길 수 있게 합니다
                ".*_hip_pitch_joint": 1.2,      
                ".*_hip_roll_joint": 0.0,        
                ".*_hip_yaw_joint": 0.0,        
                ".*_knee_.*": 2.5,              
                ".*_ankle_.*": 1.0, # 발목이 지면을 찾아가도록 1.0 유지
                
                "torso_.*": 0.0,                
                
                # 🌟 팔은 다시 콘크리트 기둥으로 단단하게 고정!
                ".*_shoulder_pitch_joint": 0.0,  
                ".*_shoulder_roll_joint": 0.0,   
                ".*_shoulder_yaw_joint": 0.0,    
                ".*_elbow_pitch_joint": 0.0,     
                ".*_elbow_roll_joint": 0.0,      
                ".*_(zero|one|two|three|four|five|six)_joint": 0.0, 
            }
        else:
            self.actions.joint_pos.scale = 0.35 

        self.scene.robot.actuators["legs"] = ImplicitActuatorCfg(
            joint_names_expr=[".*_hip_.*", ".*_knee_.*", ".*_ankle_.*", "torso_.*"],
            stiffness=250.0, damping=25.0, effort_limit=150.0, 
        )
        
        self.scene.robot.actuators["arms"] = ImplicitActuatorCfg(
            joint_names_expr=[".*_shoulder_.*", ".*_elbow_.*"], 
            stiffness=400.0, damping=40.0, effort_limit=200.0, 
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
        self.rewards.joint_pos_limits = None 
        self.rewards.termination_penalty = RewTerm(func=mdp_std.is_terminated, weight=-200.0)

        # ------------------------------------------------------
        # PHASE LOGIC
        # ------------------------------------------------------
        if PHASE == 0:
            print(f">>> [PHASE 0] BEND KNEES WITH STRONG ARM SUPPORT <<<")
            
            # 부모 클래스(G1RoughEnvCfg)의 보행용 보상들을 비활성화 (삭제 금지!)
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
            
            # 현재 훈련을 위한 활성 보상들
            self.rewards.maintain_posture = RewTerm(func=posture_maintenance_reward, weight=40.0)
            self.rewards.target_pose = RewTerm(func=target_pose_reward, weight=80.0)
            self.rewards.anti_roll = RewTerm(func=anti_roll_reward, weight=30.0)
            self.rewards.anti_split = RewTerm(func=anti_split_reward, weight=50.0)
            
            self.rewards.alive = RewTerm(func=mdp_std.is_alive, weight=2.0)
            self.rewards.action_rate = RewTerm(func=mdp_std.action_rate_l2, weight=-0.05)