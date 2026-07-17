
##
# G1 Host Standup
##

gym.register(
    id="Isaac-G1-Host-Standup-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{agents.__name__}.rsl_rl.g1:G1HostStandupEnvCfg",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl:OnPolicyRunnerCfg",
    },
)

gym.register(
    id="Isaac-G1-Host-Standup-Play-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{agents.__name__}.rsl_rl.g1:G1HostStandupEnvCfg_PLAY",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl:OnPolicyRunnerCfg",
    },
)

import gymnasium as gym
from . import flat_env_cfg_isolated

gym.register(
    id="Isaac-G1-Standup-Isolated-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": flat_env_cfg_isolated.G1HostStandupEnvCfg,
        "rsl_rl_cfg_entry_point": "isaaclab_tasks.manager_based.locomotion.velocity.config.g1.agents.rsl_rl_ppo_cfg:G1FlatPPORunnerCfg",
    },
)

gym.register(
    id="Isaac-G1-Standup-Isolated-Play-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": flat_env_cfg_isolated.G1HostStandupEnvCfg_PLAY,
        "rsl_rl_cfg_entry_point": "isaaclab_tasks.manager_based.locomotion.velocity.config.g1.agents.rsl_rl_ppo_cfg:G1FlatPPORunnerCfg",
    },
)
