import torch
from typing import TYPE_CHECKING, Dict
from isaaclab.managers import SceneEntityCfg

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv


def _get_joint_index_map(joint_names):
    return {n: i for i, n in enumerate(joint_names)}


def upright_score(
    env: "ManagerBasedRLEnv",
    asset_cfg: SceneEntityCfg,
    upright_threshold: float = 0.80,
) -> torch.Tensor:
    """
    projected_gravity_b[:,2] (gz):
      - upright(머리 위): gz ≈ -1
      - upside-down(머리 아래): gz ≈ +1
    score in [0,1]
    """
    asset = env.scene[asset_cfg.name]
    gz = asset.data.projected_gravity_b[:, 2]
    score = (-gz - upright_threshold) / (1.0 - upright_threshold + 1e-6)
    return torch.clamp(score, 0.0, 1.0)


def height_score(
    env: "ManagerBasedRLEnv",
    target_height: float,
    asset_cfg: SceneEntityCfg,
    scale: float = 0.12,
) -> torch.Tensor:
    asset = env.scene[asset_cfg.name]
    h = asset.data.root_pos_w[:, 2]
    return torch.exp(-torch.abs(h - target_height) / (scale + 1e-6))


def pose_tracking_score(
    env: "ManagerBasedRLEnv",
    asset_cfg: SceneEntityCfg,
    target_joint_pos: Dict[str, float],
    beta: float = 3.0,
) -> torch.Tensor:
    asset = env.scene[asset_cfg.name]
    joint_names = asset.joint_names
    joint_pos = asset.data.joint_pos
    idx_map = _get_joint_index_map(joint_names)

    total = torch.zeros(env.num_envs, device=env.device)
    count = 0
    for jn, tgt in target_joint_pos.items():
        if jn in idx_map:
            idx = idx_map[jn]
            err = torch.abs(joint_pos[:, idx] - float(tgt))
            total += torch.exp(-err * beta)
            count += 1

    if count == 0:
        return torch.zeros(env.num_envs, device=env.device)
    return total / float(count)


def stillness_reward(
    env: "ManagerBasedRLEnv",
    asset_cfg: SceneEntityCfg,
    beta: float = 0.2,
) -> torch.Tensor:
    asset = env.scene[asset_cfg.name]
    v = torch.sum(torch.square(asset.data.joint_vel), dim=-1)
    return torch.exp(-v * beta)


def squat_reward_stage1(
    env: "ManagerBasedRLEnv",
    asset_cfg: SceneEntityCfg,
    target_joint_pos: Dict[str, float],
    target_height: float = 0.58,
    upright_threshold: float = 0.80,
    pose_beta: float = 3.0,
    height_scale: float = 0.12,
) -> torch.Tensor:
    u = upright_score(env, asset_cfg, upright_threshold=upright_threshold)
    p = pose_tracking_score(env, asset_cfg, target_joint_pos, beta=pose_beta)
    h = height_score(env, target_height=target_height, asset_cfg=asset_cfg, scale=height_scale)
    return p * h * u


def squat_reward_stage2(
    env: "ManagerBasedRLEnv",
    asset_cfg: SceneEntityCfg,
    target_joint_pos: Dict[str, float],
    target_height: float = 0.58,
    upright_threshold: float = 0.80,
    pose_beta: float = 3.0,
    height_scale: float = 0.12,
    min_upright_weight: float = 0.25,
) -> torch.Tensor:
    u = upright_score(env, asset_cfg, upright_threshold=upright_threshold)
    u_soft = min_upright_weight + (1.0 - min_upright_weight) * u
    p = pose_tracking_score(env, asset_cfg, target_joint_pos, beta=pose_beta)
    h = height_score(env, target_height=target_height, asset_cfg=asset_cfg, scale=height_scale)
    return p * h * u_soft