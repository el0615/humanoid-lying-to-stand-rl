# Copyright (c) 2022-2025, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

from isaaclab.utils import configclass

from isaaclab_rl.rsl_rl import RslRlOnPolicyRunnerCfg, RslRlPpoActorCriticCfg, RslRlPpoAlgorithmCfg


@configclass
class G1RoughPPORunnerCfg(RslRlOnPolicyRunnerCfg):
    num_steps_per_env = 24
    max_iterations = 3000
    save_interval = 50
    experiment_name = "g1_rough"
    empirical_normalization = False
    policy = RslRlPpoActorCriticCfg(
        init_noise_std=1.0,
        actor_hidden_dims=[512, 256, 128],
        critic_hidden_dims=[512, 256, 128],
        activation="elu",
    )
    algorithm = RslRlPpoAlgorithmCfg(
        value_loss_coef=1.0,
        use_clipped_value_loss=True,
        clip_param=0.2,
        entropy_coef=0.008,
        num_learning_epochs=5,
        num_mini_batches=4,
        learning_rate=1.0e-3,
        schedule="adaptive",
        gamma=0.99,
        lam=0.95,
        desired_kl=0.01,
        max_grad_norm=1.0,
    )


@configclass
class G1FlatPPORunnerCfg(G1RoughPPORunnerCfg):
    def __post_init__(self):
        super().__post_init__()
        self.max_iterations = 5000
        self.experiment_name = "g1_flat"
        self.policy.actor_hidden_dims = [256, 128, 128]
        self.policy.critic_hidden_dims = [256, 128, 128]

@configclass
class G1GetUpPPORunnerCfg(G1RoughPPORunnerCfg):
    def __post_init__(self):
        super().__post_init__()
        self.max_iterations = 5000
        self.experiment_name = "g1_get_up"
        self.save_interval = 50
        self.policy.actor_hidden_dims = [256, 128, 128]
        self.policy.critic_hidden_dims = [256, 128, 128]


@configclass
class G1StandupIsolatedPPORunnerCfg(G1RoughPPORunnerCfg):
    """Isaac-G1-Standup-Isolated 전용 Runner — 다른 태스크와 저장 폴더 분리."""
    def __post_init__(self):
        super().__post_init__()
        self.max_iterations = 10000
        self.experiment_name = "g1_standup_isolated"  # g1_flat과 별도 폴더
        self.save_interval = 50
        self.policy.init_noise_std = 0.5          # 1.0→0.5: std 음수 발산 방지
        self.policy.actor_hidden_dims = [256, 128, 128]
        self.policy.critic_hidden_dims = [256, 128, 128]
        self.algorithm.entropy_coef = 0.01        # type: ignore[union-attr]  # 0.005→0.01: slow entropy collapse 방지
        self.algorithm.learning_rate = 3.0e-4     # type: ignore[union-attr]  # 1e-3→3e-4: 학습 안정화
        self.algorithm.max_grad_norm = 0.5        # type: ignore[union-attr]  # 1.0→0.5: gradient 폭발 방지

@configclass
class G1SitupPPORunnerCfg(G1RoughPPORunnerCfg):
    """Isaac-G1-Situp-v0 전용 Runner."""
    def __post_init__(self):
        super().__post_init__()
        self.max_iterations    = 10000
        self.experiment_name   = "g1_situp"
        self.save_interval     = 50
        self.policy.init_noise_std       = 0.5
        self.policy.actor_hidden_dims    = [256, 128, 128]
        self.policy.critic_hidden_dims   = [256, 128, 128]
        self.algorithm.entropy_coef      = 0.01   # type: ignore[union-attr]
        self.algorithm.learning_rate     = 3.0e-4 # type: ignore[union-attr]
        self.algorithm.max_grad_norm     = 0.5    # type: ignore[union-attr]


@configclass
class LeeV2PPORunnerCfg(G1RoughPPORunnerCfg):
    def __post_init__(self):
        super().__post_init__()
        self.max_iterations = 10000
        self.experiment_name = "g1_get_up_v2"
        self.save_interval = 50
        self.policy.actor_hidden_dims = [256, 128, 128]
        self.policy.critic_hidden_dims = [256, 128, 128]

@configclass
class G1JointCommandPPORunnerCfg(G1GetUpPPORunnerCfg):
    def __post_init__(self):
        super().__post_init__()

        self.max_iterations = 10000
        self.experiment_name = "g1_joint_command"
        self.empirical_normalization = True
        self.algorithm.learning_rate = 3.0e-4
        self.algorithm.max_grad_norm = 0.5
        self.algorithm.entropy_coef = 0.008
        self.algorithm.normalize_advantage_per_mini_batch = True  # type: ignore[union-attr]
        self.init_at_random_ep_len = False  # standup은 항상 Phase 1부터 시작해야 함


@configclass
class G1JointCommandPhase1PPORunnerCfg(G1JointCommandPPORunnerCfg):
    def __post_init__(self):
        super().__post_init__()
        self.max_iterations = 5000
        self.experiment_name = "g1_jc_p1"


@configclass
class G1JointCommandPhase2PPORunnerCfg(G1JointCommandPPORunnerCfg):
    def __post_init__(self):
        super().__post_init__()
        self.max_iterations = 5000
        self.experiment_name = "g1_jc_p2"


@configclass
class G1JointCommandPhase3PPORunnerCfg(G1JointCommandPPORunnerCfg):
    def __post_init__(self):
        super().__post_init__()
        self.max_iterations = 5000
        self.experiment_name = "g1_jc_p3"


@configclass
class G1JointCommandPhase4PPORunnerCfg(G1JointCommandPPORunnerCfg):
    def __post_init__(self):
        super().__post_init__()
        self.max_iterations = 5000
        self.experiment_name = "g1_jc_p4"


# ==================== Kim 전용 PPO Runner Configs ====================

@configclass
class G1KimJointCommandPPORunnerCfg(G1JointCommandPPORunnerCfg):
    def __post_init__(self):
        super().__post_init__()
        self.experiment_name = "g1_kim_jc"


@configclass
class G1KimJointCommandPhase1PPORunnerCfg(G1KimJointCommandPPORunnerCfg):
    def __post_init__(self):
        super().__post_init__()
        self.max_iterations = 5000
        self.experiment_name = "g1_kim_jc_p1"


@configclass
class G1KimJointCommandPhase2PPORunnerCfg(G1KimJointCommandPPORunnerCfg):
    def __post_init__(self):
        super().__post_init__()
        self.max_iterations = 5000
        self.experiment_name = "g1_kim_jc_p2"


@configclass
class G1KimJointCommandPhase3PPORunnerCfg(G1KimJointCommandPPORunnerCfg):
    def __post_init__(self):
        super().__post_init__()
        self.max_iterations = 5000
        self.experiment_name = "g1_kim_jc_p3"


@configclass
class G1KimJointCommandPhase4PPORunnerCfg(G1KimJointCommandPPORunnerCfg):
    def __post_init__(self):
        super().__post_init__()
        self.max_iterations = 5000
        self.experiment_name = "g1_kim_jc_p4"


@configclass
class G1KimPhase2To3PPORunnerCfg(G1KimJointCommandPPORunnerCfg):
    def __post_init__(self):
        super().__post_init__()
        self.max_iterations = 5000
        self.experiment_name = "g1_kim_jc_p2to3"


@configclass
class G1KimPhase3To4PPORunnerCfg(G1KimJointCommandPPORunnerCfg):
    def __post_init__(self):
        super().__post_init__()
        self.max_iterations = 10000
        self.experiment_name = "g1_kim_jc_p3to4"






# ==================== Jang 전용 PPO Runner Configs ====================

@configclass
class G1jangJointCommandPPORunnerCfg(G1JointCommandPPORunnerCfg):
    def __post_init__(self):
        super().__post_init__()
        self.experiment_name = "g1_jang_jc"


@configclass
class G1jangJointCommandPhase1PPORunnerCfg(G1jangJointCommandPPORunnerCfg):
    def __post_init__(self):
        super().__post_init__()
        self.max_iterations = 5000
        self.experiment_name = "g1_jang_jc_p1"


@configclass
class G1jangJointCommandPhase2PPORunnerCfg(G1jangJointCommandPPORunnerCfg):
    def __post_init__(self):
        super().__post_init__()
        self.max_iterations = 5000
        self.experiment_name = "g1_jang_jc_p2"


@configclass
class G1jangJointCommandPhase3PPORunnerCfg(G1jangJointCommandPPORunnerCfg):
    def __post_init__(self):
        super().__post_init__()
        self.max_iterations = 5000
        self.experiment_name = "g1_jang_jc_p3"


@configclass
class G1jangJointCommandPhase4PPORunnerCfg(G1jangJointCommandPPORunnerCfg):
    def __post_init__(self):
        super().__post_init__()
        self.max_iterations = 5000
        self.experiment_name = "g1_jang_jc_p4"


@configclass
class G1jangJointCommandPhase2to3PPORunnerCfg(G1jangJointCommandPPORunnerCfg):
    def __post_init__(self):
        super().__post_init__()
        self.max_iterations = 5000
        self.experiment_name = "g1_jang_jc_p2to3"

@configclass
class G1jangJointCommandPhase3To4PPORunnerCfg(G1jangJointCommandPPORunnerCfg):
    def __post_init__(self):
        super().__post_init__()
        self.max_iterations = 5000
        self.experiment_name = "g1_jang_jc_p3to4"


@configclass
class G1JointCommandPhase1To2PPORunnerCfg(G1JointCommandPPORunnerCfg):
    def __post_init__(self):
        super().__post_init__()
        self.max_iterations = 5000
        self.experiment_name = "g1_jc_p1_2"


@configclass
class G1JointCommandPhase2To3PPORunnerCfg(G1JointCommandPPORunnerCfg):
    def __post_init__(self):
        super().__post_init__()
        self.max_iterations = 5000
        self.experiment_name = "g1_jc_p2_3"


@configclass
class G1JointCommandPhase3To4PPORunnerCfg(G1JointCommandPPORunnerCfg):
    def __post_init__(self):
        super().__post_init__()
        self.max_iterations = 5000
        self.experiment_name = "g1_jc_p3_4"

# ── v2: phase_weights 제거, 각 Phase Cfg가 독립적으로 보상 설정 ──────────────

@configclass
class G1JointCommandPhase1PPORunnerCfgV2(G1JointCommandPPORunnerCfg):
    def __post_init__(self):
        super().__post_init__()
        self.max_iterations = 5000
        self.experiment_name = "g1_jc_p1_v2"


@configclass
class G1JointCommandPhase2PPORunnerCfgV2(G1JointCommandPPORunnerCfg):
    def __post_init__(self):
        super().__post_init__()
        self.max_iterations = 5000
        self.experiment_name = "g1_jc_p2_v2"


@configclass
class G1JointCommandPhase3PPORunnerCfgV2(G1JointCommandPPORunnerCfg):
    def __post_init__(self):
        super().__post_init__()
        self.max_iterations = 5000
        self.experiment_name = "g1_jc_p3_v2"


@configclass
class G1JointCommandPhase4PPORunnerCfgV2(G1JointCommandPPORunnerCfg):
    def __post_init__(self):
        super().__post_init__()
        self.max_iterations = 5000
        self.experiment_name = "g1_jc_p4_v2"
