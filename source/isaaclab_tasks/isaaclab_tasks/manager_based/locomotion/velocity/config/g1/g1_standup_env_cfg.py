import torch
from isaaclab.managers import EventTermCfg as EventTerm,RewardTermCfg as RewTerm,SceneEntityCfg
import isaaclab.envs.mdp as mdp

def randomize_joint_positions(env,env_ids,ranges:dict):
    asset=env.scene["robot"];joint_pos=asset.data.default_joint_pos[env_ids].clone();joint_names=asset.joint_names
    for joint_pattern,(min_val,max_val)in ranges.items():
        matching_indices=[i for i,name in enumerate(joint_names)if joint_pattern in name]
        for idx in matching_indices:random_offset=torch.rand(len(env_ids),device=env.device)*(max_val-min_val)+min_val;joint_pos[:,idx]+=random_offset
    asset.write_joint_state_to_sim(joint_pos,asset.data.default_joint_vel[env_ids],env_ids=env_ids)

def randomize_base_mass(env,env_ids,mass_range:tuple):
    asset=env.scene["robot"]
    # set_masses requires full (num_envs, num_bodies) tensor — subset causes size mismatch
    masses=asset.root_physx_view.get_masses().clone()  # (num_envs, num_bodies), CPU
    min_scale,max_scale=mass_range
    env_ids_cpu=env_ids.cpu()
    random_scale=torch.rand(len(env_ids),device='cpu')*(max_scale-min_scale)+min_scale
    masses[env_ids_cpu,0]=masses[env_ids_cpu,0]*random_scale  # root body만 스케일
    all_indices=torch.arange(env.num_envs,dtype=torch.int32)
    asset.root_physx_view.set_masses(masses,all_indices)

def hip_yaw_zero_reward_enhanced(env)->torch.Tensor:
    asset=env.scene["robot"];joint_pos=asset.data.joint_pos;joint_names=asset.joint_names;hip_yaw_idx=[i for i,name in enumerate(joint_names)if'hip_yaw'in name]
    if len(hip_yaw_idx)==0:return torch.zeros(env.num_envs,device=env.device)
    hip_yaw=joint_pos[:,hip_yaw_idx];avg_hip_yaw=torch.mean(torch.abs(hip_yaw),dim=1);severe_rotation=avg_hip_yaw>0.05;penalty=torch.where(severe_rotation,torch.tensor(-200.0,device=env.device),torch.tensor(0.0,device=env.device));zero_reward=torch.exp(-avg_hip_yaw*40.0);return zero_reward*100.0+penalty

def shoulder_pitch_limit_reward(env) -> torch.Tensor:
    asset = env.scene["robot"]
    joint_pos = asset.data.joint_pos
    joint_names = asset.joint_names
    shoulder_pitch_idx = [i for i, name in enumerate(joint_names) if 'shoulder_pitch' in name]
    if len(shoulder_pitch_idx) == 0:
        return torch.zeros(env.num_envs, device=env.device)
    avg_shoulder = torch.mean(joint_pos[:, shoulder_pitch_idx], dim=1)
    from isaaclab_tasks.manager_based.locomotion.velocity.config.g1.flat_env_cfg_isolated import get_current_phase
    phase = get_current_phase(env)['phase']  # (num_envs,) long tensor
    target = torch.where(phase == 2, torch.tensor(1.2, device=env.device),
             torch.where(phase == 3, torch.tensor(0.3, device=env.device),
                         torch.tensor(0.0, device=env.device)))
    max_allowed = torch.where(phase == 2, torch.tensor(1.5, device=env.device),
                  torch.where(phase == 3, torch.tensor(0.6, device=env.device),
                              torch.tensor(0.3, device=env.device)))
    error = torch.abs(avg_shoulder - target)
    target_reward = torch.exp(-error * 6.0) * 30.0
    severe_penalty = torch.where(
        torch.abs(avg_shoulder) > max_allowed,
        torch.tensor(-150.0, device=env.device),
        torch.tensor(0.0, device=env.device)
    )
    return target_reward + severe_penalty

class StandupEventCfg:
    @staticmethod
    def get_randomize_joint_positions_event():return EventTerm(func=randomize_joint_positions,mode="reset",params={"ranges":{'hip_yaw':(-0.02,0.02),'shoulder_pitch':(-0.1,0.1),'shoulder_roll':(-0.05,0.05),'elbow_pitch':(-0.1,0.1),'hip_pitch':(-0.05,0.05),'knee':(-0.1,0.1)}})
    @staticmethod
    def get_randomize_base_mass_event():return EventTerm(func=randomize_base_mass,mode="reset",params={"mass_range":(0.95,1.05)})
    @staticmethod
    def get_randomize_friction_event():return EventTerm(func=mdp.randomize_rigid_body_material,mode="startup",params={"asset_cfg":SceneEntityCfg("robot",body_names=['pelvis','left_hip_pitch_link','right_hip_pitch_link','left_hip_roll_link','right_hip_roll_link','left_hip_yaw_link','right_hip_yaw_link','torso_link','left_knee_link','right_knee_link','left_shoulder_pitch_link','right_shoulder_pitch_link','left_ankle_pitch_link','right_ankle_pitch_link','left_shoulder_roll_link','right_shoulder_roll_link','left_ankle_roll_link','right_ankle_roll_link','left_shoulder_yaw_link','right_shoulder_yaw_link','left_elbow_pitch_link','right_elbow_pitch_link','left_elbow_roll_link','right_elbow_roll_link','left_palm_link','right_palm_link']),"static_friction_range":(0.5,1.0),"dynamic_friction_range":(0.5,1.0),"restitution_range":(0.0,0.4),"num_buckets":256,"make_consistent":True})
    @staticmethod
    def get_randomize_joint_param_event():return EventTerm(func=mdp.randomize_joint_parameters,min_step_count_between_reset=720,mode="reset",params={"asset_cfg":SceneEntityCfg("robot",joint_names=".*"),"friction_distribution_params":(0.01,1.0),"viscous_friction_distribution_params":(0.3,1.5),"armature_distribution_params":(0.008,0.06),"operation":"add","distribution":"uniform"})

class StandupRewardCfg:
    @staticmethod
    def get_hip_yaw_zero_enhanced():return RewTerm(func=hip_yaw_zero_reward_enhanced,weight=2.0)
    @staticmethod
    def get_shoulder_pitch_limit():return RewTerm(func=shoulder_pitch_limit_reward,weight=2.0)
