"""
v2 원본 - 일어서기 성공했던 버전
"""
from isaaclab.utils import configclass
from isaaclab.managers import SceneEntityCfg,RewardTermCfg as RewTerm,EventTermCfg as EventTerm
from isaaclab.terrains import TerrainImporterCfg
from isaaclab.actuators import ImplicitActuatorCfg
from isaaclab.sensors import ContactSensorCfg
from isaaclab_tasks.manager_based.locomotion.velocity.config.g1.rough_env_cfg import G1RoughEnvCfg
import isaaclab.envs.mdp as mdp_std
import torch

def apply_curriculum_host_assist(env,env_ids,asset_cfg:SceneEntityCfg,target_height:float,total_training_steps:int=20000000):
    asset=env.scene[asset_cfg.name]
    root_pos_w=asset.data.root_pos_w[env_ids]
    root_lin_vel=asset.data.root_lin_vel_w[env_ids]
    
    progress=min(1.0,env.common_step_counter/float(total_training_steps))
    assist_factor=max(0.0,1.0-(progress*0.8))
    
    height_error=target_height-root_pos_w[:,2]
    total_force_z=torch.clamp(
        300.0*assist_factor+200.0*height_error*assist_factor-20.0*root_lin_vel[:,2]*assist_factor,
        min=0.0,max=500.0
    )
    
    is_standing=root_pos_w[:,2]>(target_height*0.85)
    too_high=root_pos_w[:,2]>0.65
    total_force_z[is_standing|too_high]=0.0
    
    if not hasattr(apply_curriculum_host_assist,'_torso_idx'):
        try:
            apply_curriculum_host_assist._torso_idx=asset.body_names.index('torso_link')
        except ValueError:
            apply_curriculum_host_assist._torso_idx=0
    
    forces=torch.zeros((len(env_ids),asset.num_bodies,3),device=env.device)
    forces[:,apply_curriculum_host_assist._torso_idx,2]=total_force_z
    asset.set_external_force_and_torque(forces,torch.zeros_like(forces),env_ids=env_ids,is_global=True)

def lying_stable_phase1(env,asset_cfg:SceneEntityCfg=SceneEntityCfg("robot")):
    asset=env.scene[asset_cfg.name]
    lin_vel=asset.data.root_lin_vel_w
    ang_vel=asset.data.root_ang_vel_w
    total_vel=torch.sum(torch.square(lin_vel),dim=-1)+torch.sum(torch.square(ang_vel),dim=-1)
    return torch.exp(-total_vel*3.0)*50.0

def feet_contact_reward(env,sensor_cfg:SceneEntityCfg=SceneEntityCfg("contact_forces")):
    try:
        f=env.scene.sensors[sensor_cfg.name].data.net_forces_w[:,:,2]
        if f.shape[1]>=2:
            contact=(f[:,0]>10.0)|(f[:,1]>10.0)
            return torch.where(contact,torch.tensor(20.0,device=env.device),torch.tensor(-5.0,device=env.device))
    except:pass
    return torch.zeros(env.num_envs,device=env.device)

def symmetric_joints(env,asset_cfg:SceneEntityCfg=SceneEntityCfg("robot")):
    asset=env.scene[asset_cfg.name]
    jp,jn=asset.data.joint_pos,asset.joint_names
    left_idx=[]
    right_idx=[]
    for i,n in enumerate(jn):
        if 'left' in n:
            left_idx.append(i)
            right_n=n.replace('left','right')
            try:
                right_idx.append(jn.index(right_n))
            except:pass
    if len(left_idx)>0:
        left_idx=torch.tensor(left_idx,device=env.device)
        right_idx=torch.tensor(right_idx,device=env.device)
        diff=torch.abs(jp[:,left_idx]-jp[:,right_idx])
        return torch.exp(-torch.mean(diff,dim=-1)*10.0)*30.0
    return torch.zeros(env.num_envs,device=env.device)

@configclass
class G1HostStandupEnvCfg(G1RoughEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        self.scene.terrain=TerrainImporterCfg(prim_path="/World/ground",terrain_type="plane",collision_group=-1)
        self.curriculum.terrain_levels=None
        
        self.scene.contact_forces=ContactSensorCfg(prim_path="{ENV_REGEX_NS}/Robot/.*_ankle_roll_link",history_length=3,track_air_time=True)
        
        # 성공했던 초기 자세
        self.scene.robot.init_state.pos=(0.0,0.0,0.35)
        self.scene.robot.init_state.rot=(0.707,0.0,-0.707,0.0)
        self.scene.robot.init_state.joint_pos={
            "torso_joint":0.0,
            ".*_shoulder_pitch_joint":0.0,".*_elbow_pitch_joint":0.0,
            ".*_hip_pitch_joint":0.0,".*_knee_joint":0.0,".*_ankle_pitch_joint":0.0,
            ".*_hip_roll_joint":0.0,".*_hip_yaw_joint":0.0,
            ".*_shoulder_roll_joint":0.0,".*_shoulder_yaw_joint":0.0,".*_elbow_roll_joint":0.0
        }
        self.scene.robot.init_state.joint_vel={".*":0.0}
        
        self.scene.robot.actuators["legs"]=ImplicitActuatorCfg(
            joint_names_expr=[".*_hip_.*",".*_knee_.*",".*_ankle_.*","torso_.*"],
            stiffness=200.0,damping=10.0
        )
        self.scene.robot.actuators["arms"]=ImplicitActuatorCfg(
            joint_names_expr=[".*_shoulder_.*",".*_elbow_.*"],
            stiffness=100.0,damping=8.0,effort_limit=80.0
        )
        
        self.actions.joint_pos.scale=0.4
        
        self.events.apply_host_assist=EventTerm(
            func=apply_curriculum_host_assist,mode="interval",interval_range_s=(0.0,0.0),
            params={"asset_cfg":SceneEntityCfg("robot",body_names="torso_link"),"target_height":0.72,"total_training_steps":20000000}
        )
        
        self.rewards.lying_stable_phase1=RewTerm(func=lying_stable_phase1,weight=3.0)
        self.rewards.feet_contact=RewTerm(func=feet_contact_reward,weight=2.0,params={"sensor_cfg":SceneEntityCfg("contact_forces")})
        self.rewards.symmetric_joints=RewTerm(func=symmetric_joints,weight=5.0)
        self.rewards.torso_height=RewTerm(func=mdp_std.base_height_l2,weight=10.0,params={"target_height":0.75,"asset_cfg":SceneEntityCfg("robot")})
        self.rewards.action_rate=RewTerm(func=mdp_std.action_rate_l2,weight=-0.01)
        self.rewards.joint_acc=RewTerm(func=mdp_std.joint_acc_l2,weight=-1e-6)
        
        self.observations.policy.height_scan=None
        
        self.terminations.base_contact=None
        self.terminations.illegal_contact=None
        for k in['face_forward','upright_posture','feet_air_time','track_lin_vel_xy_exp','track_ang_vel_z_exp','lin_vel_z_l2','undesired_contacts','dof_torques_l2']:
            if hasattr(self.rewards,k):
                t=getattr(self.rewards,k)
                if t:t.weight=0.0

@configclass
class G1HostStandupEnvCfg_PLAY(G1HostStandupEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        self.episode_length_s=30.0
