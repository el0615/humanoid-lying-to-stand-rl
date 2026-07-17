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
from . import mdp 
import torch

# ==========================================================
# 🎚️ [CONTROL PANEL] 커리큘럼 단계 설정
# PHASE 0: 완전 쪼그림 (Full Squat, Z=0.28m)
# PHASE 1: 로우 스쿼트 (Low Squat, Z=0.38m)
# PHASE 2: 하프 스쿼트 (Half Squat, Z=0.48m)
# PHASE 3: 하이 스쿼트 (High Squat, Z=0.58m)
# PHASE 4: 완전 기립   (Full Stand, Z=0.65m)
# ==========================================================
PHASE = 0
# ==========================================================

# ----------------------------------------------------------
# [Helper Functions] 보상 함수 모음
# ----------------------------------------------------------

def stand_curriculum_reward(env):
    """PHASE별로 목표 골반 높이를 다르게 설정하여 점진적으로 일어서기"""
    root_z = env.scene["robot"].data.root_pos_w[:, 2]
    
    # PHASE에 따른 목표 높이(Target Height) 자동 설정
    if PHASE == 0: target_h = 0.28
    elif PHASE == 1: target_h = 0.38
    elif PHASE == 2: target_h = 0.48
    elif PHASE == 3: target_h = 0.58
    else: target_h = 0.65 # PHASE 4 (완전 기립)
    
    # 목표 높이와의 차이 계산 (오차 5cm까지는 만점)
    height_error = torch.clamp(torch.abs(root_z - target_h) - 0.05, min=0.0)
    return torch.exp(-height_error * 10.0)

def com_over_feet_reward(env):
    """무게 중심(몸통)을 발등 위로 가져오기 (넘어짐 방지)"""
    root_pos = env.scene["robot"].data.root_pos_w
    try: foot_indices = env.scene["robot"].find_bodies(".*_ankle_roll_link")[0]
    except IndexError: return torch.zeros(env.num_envs, device=env.device)
    
    feet_pos_xy = env.scene["robot"].data.body_pos_w[:, foot_indices, :2]
    feet_center_xy = torch.mean(feet_pos_xy, dim=1)
    root_xy = root_pos[:, :2]
    
    distance_xy = torch.norm(root_xy - feet_center_xy, dim=1)
    return torch.exp(-distance_xy * 15.0)

def anti_roll_reward(env):
    """옆으로 넘어지지 않게 중심 잡기"""
    projected_gravity = env.scene["robot"].data.projected_gravity_b
    roll_error = torch.square(projected_gravity[:, 1])
    return torch.exp(-roll_error * 30.0)

def anti_split_reward(env):
    """일어설 때 다리가 양옆으로 찢어지는 것 방지"""
    joint_pos = env.scene["robot"].data.joint_pos
    joint_names = env.scene["robot"].joint_names
    target_indices = [i for i, n in enumerate(joint_names) if "hip_roll" in n or "hip_yaw" in n]
    if not target_indices: return torch.zeros(env.num_envs, device=env.device)
    split_error = torch.sum(torch.square(joint_pos[:, target_indices]), dim=-1)
    return torch.exp(-split_error * 30.0) # 가중치 상향 (다리 튼튼하게)

def check_fall_underground(env):
    return env.scene["robot"].data.root_pos_w[:, 2] < -0.2

# ----------------------------------------------------------
# [Environment Configuration] 환경 및 로봇 설정
# ----------------------------------------------------------

@configclass
class G1HostEnvCfg(G1RoughEnvCfg):
    def __post_init__(self):
        super().__post_init__()

        self.scene.terrain = TerrainImporterCfg(prim_path="/World/ground", terrain_type="plane", collision_group=-1)
        self.curriculum.terrain_levels = None 

        print("\n" + "="*50)
        print(f"🚀🚀🚀 [PHASE {PHASE}] CURRICULUM STAND UP 🚀🚀🚀")
        print("="*50 + "\n")

        # ==========================================
        # 1. 초기 자세 설정 (PHASE별 점진적 기립)
        # ==========================================
        self.scene.robot.init_state.rot = (1.0, 0.0, 0.0, 0.0) 
        
        # 공통 관절 설정 (허리 펴기, 팔 살짝 들기, 발목 고정)
        base_joints = {
            "torso_joint": 0.0, 
            ".*_shoulder_pitch_joint": -0.2, 
            ".*_elbow_pitch_joint": 0.2,
            ".*_ankle_pitch_joint": -0.2
        }

        # PHASE에 따라 고도(Z)와 다리(Hip, Knee) 펴는 각도 변경
        if PHASE == 0:
            self.scene.robot.init_state.pos = (0.0, 0.0, 0.28)
            base_joints.update({".*_hip_pitch_joint": -1.8, ".*_knee_joint": 2.3})
        elif PHASE == 1:
            self.scene.robot.init_state.pos = (0.0, 0.0, 0.38)
            base_joints.update({".*_hip_pitch_joint": -1.4, ".*_knee_joint": 1.8})
        elif PHASE == 2:
            self.scene.robot.init_state.pos = (0.0, 0.0, 0.48)
            base_joints.update({".*_hip_pitch_joint": -1.0, ".*_knee_joint": 1.2})
        elif PHASE == 3:
            self.scene.robot.init_state.pos = (0.0, 0.0, 0.58)
            base_joints.update({".*_hip_pitch_joint": -0.5, ".*_knee_joint": 0.6})
        elif PHASE >= 4:
            self.scene.robot.init_state.pos = (0.0, 0.0, 0.65)
            base_joints.update({".*_hip_pitch_joint": 0.0, ".*_knee_joint": 0.0}) # 완전히 쫙 편 상태

        self.scene.robot.init_state.joint_pos = base_joints

        # ==========================================
        # 2. 물리 엔진 및 액션 세팅
        # ==========================================
        self.events.randomize_arm_collider = EventTerm(
            func=mdp_std.randomize_rigid_body_collider_offsets,
            mode="startup",
            params={
                "asset_cfg": SceneEntityCfg("robot", body_names=[".*_elbow_.*", ".*_palm_link"]),
                "contact_offset_distribution_params": (0.004, 0.006),
                "distribution": "uniform",
            },
        )

        self.events.reset_base.params["pose_range"] = {"x": (-0.05, 0.05), "y": (-0.05, 0.05), "yaw": (-0.05, 0.05)}
        self.events.reset_base.params["velocity_range"] = {
            "x": (0.0, 0.0), "y": (0.0, 0.0), "z": (0.0, 0.0),
            "roll": (0.0, 0.0), "pitch": (0.0, 0.0), "yaw": (0.0, 0.0)
        }

        # 일어서려면 전신 제어가 필요하므로 모든 관절 오픈
        self.actions.joint_pos.joint_names = [".*"]
        self.actions.joint_pos.scale = {".*": 0.35} 

        self.scene.robot.actuators["legs"] = ImplicitActuatorCfg(
            joint_names_expr=[".*_hip_.*", ".*_knee_.*", ".*_ankle_.*", "torso_.*"],
            stiffness=120.0, damping=10.0, 
        )
        self.scene.robot.actuators["arms"] = ImplicitActuatorCfg(
            joint_names_expr=[".*_shoulder_.*", ".*_elbow_.*"], 
            stiffness=400.0, damping=30.0, effort_limit=400.0, 
        )
        self.scene.robot.actuators["hands"] = ImplicitActuatorCfg(
            joint_names_expr=[".*_(zero|one|two|three|four|five|six)_joint"],
            stiffness=40.0, damping=2.0, effort_limit=20.0,
        )

        self.terminations.base_contact = None 
        self.terminations.fall_underground = TermTerm(func=check_fall_underground, time_out=False)

        # ==========================================
        # 3. 보상 설정 (걷기 끄고 기립에 올인)
        # ==========================================
        self.rewards.joint_pos_limits = RewTerm(func=mdp_std.joint_pos_limits, weight=-50.0) 
        self.rewards.termination_penalty = RewTerm(func=mdp_std.is_terminated, weight=-200.0)

        # 기본 걷기 보상 비활성화 (충돌 방지)
        self.rewards.track_lin_vel_xy_exp = None
        self.rewards.track_ang_vel_z_exp = None
        self.rewards.feet_air_time = None
        self.rewards.ang_vel_xy_l2 = None
        self.rewards.flat_orientation_l2 = NoneS