import gymnasium as gym
#
# SPDX-License-Identifier: BSD-3-Clause

"""Locomotion environments with velocity-tracking commands.

These environments are based on the `legged_gym` environments provided by Rudin et al.

Reference:
    https://github.com/leggedrobotics/legged_gym
"""

gym.register(
    id="Isaac-G1-Host-Standup-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": "isaaclab_tasks.manager_based.locomotion.velocity.agents.rsl_rl.g1:G1HostStandupEnvCfg",
        "rsl_rl_cfg_entry_point": "isaaclab_tasks.manager_based.locomotion.velocity.agents.rsl_rl:OnPolicyRunnerCfg",
    },
)

gym.register(
    id="Isaac-G1-Host-Standup-Play-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": "isaaclab_tasks.manager_based.locomotion.velocity.agents.rsl_rl.g1:G1HostStandupEnvCfg_PLAY",
        "rsl_rl_cfg_entry_point": "isaaclab_tasks.manager_based.locomotion.velocity.agents.rsl_rl:OnPolicyRunnerCfg",
    },
)

##
# G1 Host Standup
##

gym.register(
    id="Isaac-G1-Host-Standup-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": "isaaclab_tasks.manager_based.locomotion.velocity.agents.rsl_rl.g1:G1HostStandupEnvCfg",
        "rsl_rl_cfg_entry_point": "isaaclab_tasks.manager_based.locomotion.velocity.agents.rsl_rl:OnPolicyRunnerCfg",
    },
)

gym.register(
    id="Isaac-G1-Host-Standup-Play-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": "isaaclab_tasks.manager_based.locomotion.velocity.agents.rsl_rl.g1:G1HostStandupEnvCfg_PLAY",
        "rsl_rl_cfg_entry_point": "isaaclab_tasks.manager_based.locomotion.velocity.agents.rsl_rl:OnPolicyRunnerCfg",
    },
)

##
# G1 Host Standup
##

gym.register(
    id="Isaac-G1-Host-Standup-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": "isaaclab_tasks.manager_based.locomotion.velocity.agents.rsl_rl.g1:G1HostStandupEnvCfg",
        "rsl_rl_cfg_entry_point": "isaaclab_tasks.manager_based.locomotion.velocity.agents.rsl_rl:OnPolicyRunnerCfg",
    },
)

gym.register(
    id="Isaac-G1-Host-Standup-Play-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": "isaaclab_tasks.manager_based.locomotion.velocity.agents.rsl_rl.g1:G1HostStandupEnvCfg_PLAY",
        "rsl_rl_cfg_entry_point": "isaaclab_tasks.manager_based.locomotion.velocity.agents.rsl_rl:OnPolicyRunnerCfg",
    },
)

##
# G1 Host Standup
##

gym.register(
    id="Isaac-G1-Host-Standup-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": "isaaclab_tasks.manager_based.locomotion.velocity.agents.rsl_rl.g1:G1HostStandupEnvCfg",
        "rsl_rl_cfg_entry_point": "isaaclab_tasks.manager_based.locomotion.velocity.agents.rsl_rl:OnPolicyRunnerCfg",
    },
)

gym.register(
    id="Isaac-G1-Host-Standup-Play-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": "isaaclab_tasks.manager_based.locomotion.velocity.agents.rsl_rl.g1:G1HostStandupEnvCfg_PLAY",
        "rsl_rl_cfg_entry_point": "isaaclab_tasks.manager_based.locomotion.velocity.agents.rsl_rl:OnPolicyRunnerCfg",
    },
)
