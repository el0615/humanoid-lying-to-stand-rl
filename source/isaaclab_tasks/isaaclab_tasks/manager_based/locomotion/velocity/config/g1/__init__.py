# Copyright (c) 2022-2025, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

import gymnasium as gym

from . import agents
from .flat_env_cfg import G1FlatEnvCfg
from .rough_env_cfg import G1RoughEnvCfg
from .g1_host_standup_fixed import G1HoSTStandupEnvCfg, G1HoSTStandupEnvCfg_PLAY
from .g1_host_standup_supine import G1HoSTSupineEnvCfg, G1HoSTSupineEnvCfg_PLAY
from .host_g1_cfg import G1HostEnvCfg
from .host_standup_cfg import G1HostStandupEnvCfg
from .agents.rsl_rl_ppo_cfg import (
    G1RoughPPORunnerCfg,
    G1StandupIsolatedPPORunnerCfg,
    G1SitupPPORunnerCfg,
    G1KimJointCommandPhase1PPORunnerCfg,
    G1KimJointCommandPhase2PPORunnerCfg,
    G1KimJointCommandPhase3PPORunnerCfg,
    G1KimJointCommandPhase4PPORunnerCfg,
    G1KimPhase2To3PPORunnerCfg,
    G1KimPhase3To4PPORunnerCfg,
)
from . import flat_env_cfg_isolated
from . import g1_situp_env_cfg

##
# Register Gym environments.
##

gym.register(
    id="Isaac-Velocity-Rough-G1-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": G1RoughEnvCfg,
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:G1RoughPPORunnerCfg",
    },
)

gym.register(
    id="Isaac-Velocity-Rough-G1-Play-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.rough_env_cfg:G1RoughEnvCfg_PLAY",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:G1RoughPPORunnerCfg",
        "skrl_cfg_entry_point": f"{agents.__name__}:skrl_rough_ppo_cfg.yaml",
    },
)

gym.register(
    id="Isaac-Velocity-Flat-G1-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": G1FlatEnvCfg,
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:G1FlatPPORunnerCfg",
        "skrl_cfg_entry_point": f"{agents.__name__}:skrl_flat_ppo_cfg.yaml",
    },
)

gym.register(
    id="Isaac-Velocity-Flat-G1-Play-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.flat_env_cfg:G1FlatEnvCfg_PLAY",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:G1FlatPPORunnerCfg",
        "skrl_cfg_entry_point": f"{agents.__name__}:skrl_flat_ppo_cfg.yaml",
    },
)

gym.register(
    id="Jang_work",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.jang4:G1HostEnvCfg",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:G1FlatPPORunnerCfg",
    },
)

gym.register(
    id="Kim_work",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.flat_env_cfg:G1FlatEnvCfg",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:G1FlatPPORunnerCfg",
        "skrl_cfg_entry_point": f"{agents.__name__}:skrl_flat_ppo_cfg.yaml",
    },
)

gym.register(
    id="Lee_work",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.lee:G1GetUpPhase1Cfg",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:G1GetUpPPORunnerCfg",
    },
)

gym.register(
    id="Lee_work_v2",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.lee_v2:G1GetUpV2Cfg",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:LeeV2PPORunnerCfg",
    },
)

gym.register(
    id="Isaac-G1-Host-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": G1HostEnvCfg,
        "rsl_rl_cfg_entry_point": G1RoughPPORunnerCfg,
    },
)

gym.register(
    id="Isaac-G1-Host-Standup-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": G1HostStandupEnvCfg,
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:G1RoughPPORunnerCfg",
    },
)

gym.register(
    id="G1-HoST-Supine",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": G1HoSTSupineEnvCfg,
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:G1RoughPPORunnerCfg",
    },
)

gym.register(
    id="G1-HoST-Supine-Play",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": G1HoSTSupineEnvCfg_PLAY,
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:G1RoughPPORunnerCfg",
    },
)

gym.register(
    id="G1-HoST-Standup",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": G1HoSTStandupEnvCfg,
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:G1RoughPPORunnerCfg",
    },
)

gym.register(
    id="G1-HoST-Standup-Play",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": G1HoSTStandupEnvCfg_PLAY,
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:G1RoughPPORunnerCfg",
    },
)

# ==================== 독립 일어서기 환경 ====================

# v2: flat terrain + 기립 전용 관절 마찰 분리 (팀원 영향 없음)
# 이부분 오류가 발생해서 잠시 주석처리 해두었습니다 _이지환_
# from . import g1_standup_v2_env_cfg

# gym.register(
#     id="Isaac-G1-Standup-v2",
#     entry_point="isaaclab.envs:ManagerBasedRLEnv",
#     disable_env_checker=True,
#     kwargs={
#         "env_cfg_entry_point": g1_standup_v2_env_cfg.G1StandupV2EnvCfg,
#         "rsl_rl_cfg_entry_point": "isaaclab_tasks.manager_based.locomotion.velocity.config.g1.agents.rsl_rl_ppo_cfg:G1FlatPPORunnerCfg",
#     },
# )

# gym.register(
#     id="Isaac-G1-Standup-v2-Play",
#     entry_point="isaaclab.envs:ManagerBasedRLEnv",
#     disable_env_checker=True,
#     kwargs={
#         "env_cfg_entry_point": g1_standup_v2_env_cfg.G1StandupV2EnvCfg_PLAY,
#         "rsl_rl_cfg_entry_point": "isaaclab_tasks.manager_based.locomotion.velocity.config.g1.agents.rsl_rl_ppo_cfg:G1FlatPPORunnerCfg",
#     },
# )

gym.register(
    id="Isaac-G1-Situp-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": g1_situp_env_cfg.G1SitupEnvCfg,
        "rsl_rl_cfg_entry_point": G1SitupPPORunnerCfg,
    },
)

gym.register(
    id="Isaac-G1-Situp-Play-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": g1_situp_env_cfg.G1SitupEnvCfg_PLAY,
        "rsl_rl_cfg_entry_point": G1SitupPPORunnerCfg,
    },
)

gym.register(
    id="Isaac-G1-Standup-Isolated-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": flat_env_cfg_isolated.G1HostStandupEnvCfg,
        "rsl_rl_cfg_entry_point": G1StandupIsolatedPPORunnerCfg,  # 전용 폴더: logs/rsl_rl/g1_standup_isolated/
    },
)

gym.register(
    id="Isaac-G1-Standup-Isolated-Play-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": flat_env_cfg_isolated.G1HostStandupEnvCfg_PLAY,
        "rsl_rl_cfg_entry_point": G1StandupIsolatedPPORunnerCfg,  # 전용 폴더: logs/rsl_rl/g1_standup_isolated/
    },
)

gym.register(
    id="G1-JointCommand-Phase1-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.joint_command:G1JointCommandPhase1EnvCfg",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:G1JointCommandPhase1PPORunnerCfg",
    },
)

gym.register(
    id="G1-JointCommand-Phase2-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.joint_command:G1JointCommandPhase2EnvCfg",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:G1JointCommandPhase2PPORunnerCfg",
    },
)

gym.register(
    id="G1-JointCommand-Phase3-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.joint_command:G1JointCommandPhase3EnvCfg",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:G1JointCommandPhase3PPORunnerCfg",
    },
)

gym.register(
    id="G1-JointCommand-Phase4-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.joint_command:G1JointCommandPhase4EnvCfg",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:G1JointCommandPhase4PPORunnerCfg",
    },
)

# ==================== Kim 전용 환경 ====================

gym.register(
    id="G1-Kim-JointCommand-Phase1-v0",
    entry_point=f"{__name__}.kim_joint_command:G1JointCommandEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.kim_joint_command:G1JointCommandPhase1EnvCfg",
        "rsl_rl_cfg_entry_point": G1KimJointCommandPhase1PPORunnerCfg,
    },
)

gym.register(
    id="G1-Kim-JointCommand-Phase2-v0",
    entry_point=f"{__name__}.kim_joint_command:G1JointCommandEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.kim_joint_command:G1JointCommandPhase2EnvCfg",
        "rsl_rl_cfg_entry_point": G1KimJointCommandPhase2PPORunnerCfg,
    },
)

gym.register(
    id="G1-Kim-JointCommand-Phase3-v0",
    entry_point=f"{__name__}.kim_joint_command:G1JointCommandEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.kim_joint_command:G1JointCommandPhase3EnvCfg",
        "rsl_rl_cfg_entry_point": G1KimJointCommandPhase3PPORunnerCfg,
    },
)

gym.register(
    id="G1-Kim-JointCommand-Phase4-v0",
    entry_point=f"{__name__}.kim_joint_command:G1JointCommandEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.kim_joint_command:G1JointCommandPhase4EnvCfg",
        "rsl_rl_cfg_entry_point": G1KimJointCommandPhase4PPORunnerCfg,
    },
)

gym.register(
    id="G1-Kim-Phase2To3-v0",
    entry_point=f"{__name__}.kim_joint_command:G1JointCommandEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.kim_joint_command:G1KimPhase2To3EnvCfg",
        "rsl_rl_cfg_entry_point": G1KimPhase2To3PPORunnerCfg,
    },
)

gym.register(
    id="G1-Kim-Phase3To4-v0",
    entry_point=f"{__name__}.kim_joint_command:G1JointCommandEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.kim_joint_command:G1KimPhase3To4EnvCfg",
        "rsl_rl_cfg_entry_point": G1KimPhase3To4PPORunnerCfg,
    },
)







gym.register(
    id="G1-jang-JointCommand-Phase1-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.jang_joint_command:G1JointCommandPhase1EnvCfg",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:G1jangJointCommandPhase1PPORunnerCfg",
    },
)

gym.register(
    id="G1-jang-JointCommand-Phase2-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.jang_joint_command:G1JointCommandPhase2EnvCfg",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:G1jangJointCommandPhase2PPORunnerCfg",
    },
)

gym.register(
    id="G1-jang-JointCommand-Phase3-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.jang_joint_command:G1JointCommandPhase3EnvCfg",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:G1jangJointCommandPhase3PPORunnerCfg",
    },
)

gym.register(
    id="G1-jang-JointCommand-Phase4-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.jang_joint_command:G1JointCommandPhase4EnvCfg",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:G1jangJointCommandPhase4PPORunnerCfg",
    },
)


gym.register(
    id="G1-jang-Phase2To3-v0",
    entry_point=f"{__name__}.jang_joint_command:G1JointCommandEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.jang_joint_command_p2_3:G1JointCommandPhase2To3EnvCfg",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:G1jangJointCommandPhase2to3PPORunnerCfg",
    },
)




gym.register(
    id="G1-jang-Phase3To4-v0",
    entry_point=f"{__name__}.jang_joint_command:G1JointCommandEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.jang_joint_command_p3_4:G1JointCommandPhase3To4EnvCfg",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:G1jangJointCommandPhase3To4PPORunnerCfg",
    },
)
































gym.register(
    id="G1-JointCommand-Phase1-2-v0",
    entry_point=f"{__name__}.joint_command:G1JointCommandEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.joint_command_p1_2:G1JointCommandPhase1To2EnvCfg",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:G1JointCommandPhase1To2PPORunnerCfg",
    },
)

gym.register(
    id="G1-JointCommand-Phase2-3-v0",
    entry_point=f"{__name__}.joint_command:G1JointCommandEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.joint_command_p2_3:G1JointCommandPhase2To3EnvCfg",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:G1JointCommandPhase2To3PPORunnerCfg",
    },
)

gym.register(
    id="G1-JointCommand-Phase3-4-v0",
    entry_point=f"{__name__}.joint_command:G1JointCommandEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.joint_command_p3_4:G1JointCommandPhase3To4EnvCfg",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:G1JointCommandPhase3To4PPORunnerCfg",
    },
)



gym.register(
    id="G1-JointCommand-Phase1-v2",
    entry_point=f"{__name__}.joint_command_v2:G1JointCommandEnvV2",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.joint_command_v2:G1JointCommandPhase1EnvCfgV2",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:G1JointCommandPhase1PPORunnerCfgV2",
    },
)

gym.register(
    id="G1-JointCommand-Phase2-v2",
    entry_point=f"{__name__}.joint_command_v2:G1JointCommandEnvV2",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.joint_command_v2:G1JointCommandPhase2EnvCfgV2",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:G1JointCommandPhase2PPORunnerCfgV2",
    },
)

gym.register(
    id="G1-JointCommand-Phase3-v2",
    entry_point=f"{__name__}.joint_command_v2:G1JointCommandEnvV2",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.joint_command_v2:G1JointCommandPhase3EnvCfgV2",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:G1JointCommandPhase3PPORunnerCfgV2",
    },
)

gym.register(
    id="G1-JointCommand-Phase4-v2",
    entry_point=f"{__name__}.joint_command_v2:G1JointCommandEnvV2",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.joint_command_v2:G1JointCommandPhase4EnvCfgV2",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:G1JointCommandPhase4PPORunnerCfgV2",
    },
)
