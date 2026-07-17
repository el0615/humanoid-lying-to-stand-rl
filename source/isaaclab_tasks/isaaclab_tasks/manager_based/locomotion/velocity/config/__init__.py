import gymnasium as gym

# Copyright (c) 2022-2025, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Configurations for velocity-based locomotion environments."""

# We leave this file empty since we don't want to expose any configs in this package directly.
# We still need this file to import the "config" module in the parent package.

##
# G1 Host Standup
##

# gym.register(
#     id="Isaac-G1-Host-Standup-v0",
#     entry_point="isaaclab.envs:ManagerBasedRLEnv",
#     disable_env_checker=True,
#     kwargs={
#         "env_cfg_entry_point": "isaaclab_tasks.manager_based.locomotion.velocity.agents.rsl_rl.g1:G1HostStandupEnvCfg",
#         "rsl_rl_cfg_entry_point": "isaaclab_tasks.manager_based.locomotion.velocity.agents.rsl_rl:OnPolicyRunnerCfg",
#     },
# )

# gym.register(
#     id="Isaac-G1-Host-Standup-Play-v0",
#     entry_point="isaaclab.envs:ManagerBasedRLEnv",
#     disable_env_checker=True,
#     kwargs={
#         "env_cfg_entry_point": "isaaclab_tasks.manager_based.locomotion.velocity.agents.rsl_rl.g1:G1HostStandupEnvCfg_PLAY",
#         "rsl_rl_cfg_entry_point": "isaaclab_tasks.manager_based.locomotion.velocity.agents.rsl_rl:OnPolicyRunnerCfg",
#     },
# )
