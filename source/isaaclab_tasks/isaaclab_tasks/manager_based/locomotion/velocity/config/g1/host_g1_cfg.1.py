from isaaclab.utils import configclass
from isaaclab.managers import SceneEntityCfg, RewardTermCfg as RewTerm, TerminationTermCfg as DoneTerm, EventTermCfg as EventTerm
from isaaclab_rl.rsl_rl import RslRlOnPolicyRunnerCfg, RslRlPpoAlgorithmCfg, RslRlPpoActorCriticCfg
import isaaclab.envs.mdp as mdp_base # 기본 mdp 가져오기

from .rough_env_cfg import G1RoughEnvCfg
from . import mdp

@configclass
class G1HostEnvCfg(G1RoughEnvCfg):
    def __post_init__(self):
        super().__post_init__()

        # change terrain to flat
        self.scene.terrain.terrain_type = "plane"
        self.scene.terrain.terrain_generator = None
        self.curriculum.terrain_levels = None

        # --- 1. 초기화 설정 (로봇을 바닥에 눕힘) ---
        # 로봇이 하늘에서 스폰되는 높이를 낮춤 (눕기 위해)
        self.scene.robot.init_state.pos = (0.0, 0.0, 1.0) 
        

        # --- 2. 종료 조건 수정 (중요!) ---
        # 기존에는 몸체가 바닥에 닿으면 종료(base_contact)되었으나, Stand-up은 바닥에서 시작해야 하므로 이를 끕니다.
        self.terminations.base_contact = None 
        # 대신 너무 멀리 도망가거나 시간이 다 되면 종료
        self.terminations.time_out = DoneTerm(func=mdp_base.time_out, time_out=True)

        # --- 3. 리셋 이벤트 (눕힌 자세로 리셋) ---
        # 매 에피소드 시작 시 로봇의 관절을 '눕거나 구부린' 자세로 강제 설정 (선택 사항)
        # 기본값으로 두어도 중력 때문에 엎드리게 되지만, 특정 자세를 원하면 여기서 조절합니다.

        # --- 4. 보상 설정 (HoST 방식) ---
        self.rewards.torso_height = RewTerm(
            func=mdp.host_torso_height_reward,
            weight=15.0,
            params={"target_height": 0.74, "asset_cfg": SceneEntityCfg("robot")},
        )
        self.rewards.face_forward = RewTerm(
            func=mdp.host_face_forward_reward,
            weight=2.0,
            params={"asset_cfg": SceneEntityCfg("robot")},
        )
        # 일어서는 과정에서 에너지를 너무 많이 쓰지 않게 패널티 강화
        self.rewards.action_rate_l2.weight = -0.01

@configclass
class G1HostPPOCfg(RslRlOnPolicyRunnerCfg):
    # (PPO 설정은 이전과 동일하게 유지)
    algorithm = RslRlPpoAlgorithmCfg(
        value_loss_coef=1.0,
        use_clipped_value_loss=True,
        clip_param=0.2,
        entropy_coef=0.01,
        num_learning_epochs=5,
        num_mini_batches=4,
        learning_rate=1.0e-3,
        schedule="adaptive",
        gamma=0.99,
        lam=0.95,
        desired_kl=0.01,
        max_grad_norm=1.0,
    )
    policy = RslRlPpoActorCriticCfg(
        init_noise_std=1.0,
        actor_hidden_dims=[512, 256, 128],
        critic_hidden_dims=[512, 256, 128],
        activation="elu",
    )
    num_steps_per_env = 24
    max_iterations = 2000 # 기어 다니던 로봇이 일어서려면 더 많은 학습이 필요할 수 있습니다.
    save_interval = 50
    experiment_name = "g1_stand_up"
    run_name = "HoST_G1_Standup"
    logger = "tensorboard"