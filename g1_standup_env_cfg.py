import torch
from isaaclab.utils import configclass
from isaaclab.managers import EventTermCfg as EventTerm,RewardTermCfg as RewTerm,SceneEntityCfg
import isaaclab.envs.mdp as mdp

def randomize_joint_positions(env,env_ids,ranges:dict):
    asset=env.scene["robot"];joint_pos=asset.data.default_joint_pos[env_ids].clone();joint_names=asset.joint_names
    for joint_pattern,(min_val,max_val)in ranges.items():
        matching_indices=[i for i,name in enumerate(joint_names)if joint_pattern in name]
        for idx in matching_indices:random_offset=torch.rand(len(env_ids),device=env.device)*(max_val-min_val)+min_val;joint_pos[:,idx]+=random_offset
    asset.write_joint_state_to_sim(joint_pos,asset.data.default_joint_vel[env_ids],env_ids=env_ids)

def randomize_base_mass(env,env_ids,mass_range:tuple):
    asset=env.scene["robot"];default_mass=asset.root_physx_view.get_masses()[0].clone();min_scale,max_scale=mass_range;random_scale=torch.rand(len(env_ids),device=env.device)*(max_scale-min_scale)+min_scale;new_mass=default_mass*random_scale.unsqueeze(1);asset.root_physx_view.set_masses(new_mass,env_ids)

def hip_yaw_zero_reward_enhanced(env)->torch.Tensor:
    asset=env.scene["robot"];joint_pos=asset.data.joint_pos;joint_names=asset.joint_names;hip_yaw_idx=[i for i,name in enumerate(joint_names)if'hip_yaw'in name]
    if len(hip_yaw_idx)==0:return torch.zeros(env.num_envs,device=env.device)
    hip_yaw=joint_pos[:,hip_yaw_idx];avg_hip_yaw=torch.mean(torch.abs(hip_yaw),dim=1);severe_rotation=avg_hip_yaw>0.05;penalty=torch.where(severe_rotation,torch.tensor(-200.0,device=env.device),torch.tensor(0.0,device=env.device));zero_reward=torch.exp(-avg_hip_yaw*40.0);return zero_reward*100.0+penalty

def shoulder_pitch_limit_reward(env)->torch.Tensor:
    asset=env.scene["robot"];joint_pos=asset.data.joint_pos;joint_names=asset.joint_names;shoulder_pitch_idx=[i for i,name in enumerate(joint_names)if'shoulder_pitch'in name]
    if len(shoulder_pitch_idx)==0:return torch.zeros(env.num_envs,device=env.device)
    shoulder_pitch=joint_pos[:,shoulder_pitch_idx];avg_shoulder=torch.mean(shoulder_pitch,dim=1)
    from isaaclab_tasks.manager_based.locomotion.velocity.config.g1.flat_env_cfg_isolated import get_current_phase
    phase_info=get_current_phase(env);phase=phase_info['phase']
    if phase==2:target,max_allowed=1.2,1.5
    elif phase==3:target,max_allowed=0.3,0.6
    else:target,max_allowed=0.0,0.3
    error=torch.abs(avg_shoulder-target);target_reward=torch.exp(-error*6.0)*30.0;excessive_rotation=torch.abs(avg_shoulder)>max_allowed;severe_penalty=torch.where(excessive_rotation,torch.tensor(-150.0,device=env.device),torch.tensor(0.0,device=env.device));return target_reward+severe_penalty

@configclass
class StandupEventCfg:
    @staticmethod
    def get_randomize_joint_positions_event():return EventTerm(func=randomize_joint_positions,mode="reset",params={"ranges":{'hip_yaw':(-0.02,0.02),'shoulder_pitch':(-0.1,0.1),'shoulder_roll':(-0.05,0.05),'elbow_pitch':(-0.1,0.1),'hip_pitch':(-0.05,0.05),'knee':(-0.1,0.1)}})
    @staticmethod
    def get_randomize_base_mass_event():return EventTerm(func=randomize_base_mass,mode="reset",params={"mass_range":(0.95,1.05)})
    @staticmethod
    def get_randomize_friction_event():return EventTerm(func=mdp.randomize_rigid_body_material,mode="startup",params={"asset_cfg":SceneEntityCfg("robot",body_names=['pelvis','left_hip_pitch_link','right_hip_pitch_link','waist_yaw_link','left_hip_roll_link','right_hip_roll_link','waist_roll_link','left_hip_yaw_link','right_hip_yaw_link','torso_link','left_knee_link','right_knee_link','left_shoulder_pitch_link','right_shoulder_pitch_link','left_ankle_pitch_link','right_ankle_pitch_link','left_shoulder_roll_link','right_shoulder_roll_link','left_ankle_roll_link','right_ankle_roll_link','left_shoulder_yaw_link','right_shoulder_yaw_link','left_elbow_link','right_elbow_link','left_wrist_roll_link','right_wrist_roll_link','left_wrist_pitch_link','right_wrist_pitch_link','left_wrist_yaw_link','right_wrist_yaw_link']),"static_friction_range":(0.5,1.0),"dynamic_friction_range":(0.5,1.0),"restitution_range":(0.0,0.4),"num_buckets":256,"make_consistent":True})
    @staticmethod
    def get_randomize_joint_param_event():return EventTerm(func=mdp.randomize_joint_parameters,min_step_count_between_reset=720,mode="reset",params={"asset_cfg":SceneEntityCfg("robot",joint_names=".*"),"friction_distribution_params":(0.01,1.0),"viscous_friction_distribution_params":(0.3,1.5),"armature_distribution_params":(0.008,0.06),"operation":"add","distribution":"uniform"})

@configclass
class StandupRewardCfg:
    @staticmethod
    def get_hip_yaw_zero_enhanced():return RewTerm(func=hip_yaw_zero_reward_enhanced,weight=2.0)
    @staticmethod
    def get_shoulder_pitch_limit():return RewTerm(func=shoulder_pitch_limit_reward,weight=2.0)
