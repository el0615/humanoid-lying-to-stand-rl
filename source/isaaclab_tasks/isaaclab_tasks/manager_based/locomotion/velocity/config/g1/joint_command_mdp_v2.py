from __future__ import annotations

from collections.abc import Sequence

import torch
from isaaclab.managers import CommandTerm, CommandTermCfg, SceneEntityCfg
from isaaclab.utils import configclass
from isaaclab.utils.math import quat_apply


PHASE_DURATIONS = (2.5, 2.5, 2.5, 2.5)
PHASE_COUNT = 4
COMMAND_SCALAR_DIM = 6

COMMAND_PHASE_ID = 0
COMMAND_PHASE_PROGRESS = 1
COMMAND_TARGET_TORSO_HEIGHT = 2
COMMAND_TARGET_PELVIS_HEIGHT = 3
COMMAND_TARGET_UPRIGHT = 4
COMMAND_TARGET_COM_SIGMA = 5
COMMAND_JOINT_START = COMMAND_SCALAR_DIM

COMMAND_JOINT_NAMES = [
    "left_hip_yaw_joint",
    "right_hip_yaw_joint",
    "left_hip_roll_joint",
    "right_hip_roll_joint",
    "left_hip_pitch_joint",
    "right_hip_pitch_joint",
    "left_knee_joint",
    "right_knee_joint",
    "waist_yaw_joint",
    "waist_roll_joint",
    "waist_pitch_joint",
    "left_ankle_pitch_joint",
    "right_ankle_pitch_joint",
    "left_ankle_roll_joint",
    "right_ankle_roll_joint",
    "left_shoulder_pitch_joint",
    "right_shoulder_pitch_joint",
    "left_shoulder_roll_joint",
    "right_shoulder_roll_joint",
    "left_shoulder_yaw_joint",
    "right_shoulder_yaw_joint",
    "left_elbow_joint",
    "right_elbow_joint",
    "left_wrist_roll_joint",
    "right_wrist_roll_joint",
    "left_wrist_pitch_joint",
    "right_wrist_pitch_joint",
    "left_wrist_yaw_joint",
    "right_wrist_yaw_joint",
]


PHASE_TARGETS = [
    # ── Phase 1: 초기 눕기 → 상체 들기 ──────────────────────────────────────
    {
        "torso_height": 0.354,
        "pelvis_height": 0.072,
        "upright": 0.89,
        "com_sigma": 0.80,
        "joints": {
            "left_hip_pitch_joint":   -1.3,
            "right_hip_pitch_joint":  -1.3,
            "left_knee_joint":         0.1,
            "right_knee_joint":        0.1,
            "waist_yaw_joint":         0.0,
            "waist_roll_joint":        0.0,
            "waist_pitch_joint":       0.0,
            "left_ankle_pitch_joint":  -0.05,
            "right_ankle_pitch_joint": -0.05,
            "left_shoulder_pitch_joint":  1.06,
            "right_shoulder_pitch_joint": 1.06,
            "left_shoulder_roll_joint":   0.3,
            "right_shoulder_roll_joint":  -0.3,
            "left_elbow_joint":        1.57,
            "right_elbow_joint":       1.57,
            "left_wrist_pitch_joint":  0.0,
            "right_wrist_pitch_joint": 0.0,
        },
    },
    # ── Phase 2: 쪼그려 앉기 ────────────────────────────────────────────────
    {
        "torso_height": 0.343,
        "pelvis_height": 0.073,
        "upright": 0.82,
        "com_sigma": 0.65,
        "joints": {
            "left_hip_pitch_joint":   -2.4,
            "right_hip_pitch_joint":  -2.4,
            "left_knee_joint":         2.8,
            "right_knee_joint":        2.8,
            "waist_yaw_joint":         0.0,
            "waist_roll_joint":        0.0,
            "waist_pitch_joint":       0.0,
            "left_ankle_pitch_joint":  -0.7,
            "right_ankle_pitch_joint": -0.7,
            "left_shoulder_pitch_joint":  1.09,
            "right_shoulder_pitch_joint": 1.09,
            "left_shoulder_roll_joint":   0.3,
            "right_shoulder_roll_joint":  -0.3,
            "left_elbow_joint":        1.57,
            "right_elbow_joint":       1.57,
        },
    },
    # ── Phase 3: 무릎 세우기 ────────────────────────────────────────────────
    {
        "torso_height": 0.384,
        "pelvis_height": 0.126,
        "upright": 0.87,
        "com_sigma": 0.40,
        "joints": {
            "left_hip_pitch_joint":   -2.5,
            "right_hip_pitch_joint":  -2.5,
            "left_knee_joint":         2.80,
            "right_knee_joint":        2.80,
            "waist_yaw_joint":         0.0,
            "waist_roll_joint":        0.0,
            "waist_pitch_joint":       0.0,
            "left_ankle_pitch_joint":  -0.7,
            "right_ankle_pitch_joint": -0.7,
            "left_shoulder_pitch_joint":  0.1,
            "right_shoulder_pitch_joint": 0.1,
            "left_shoulder_roll_joint":   0.3,
            "right_shoulder_roll_joint":  -0.3,
            "left_elbow_joint":        1.57,
            "right_elbow_joint":       1.57,
        },
    },
    # ── Phase 4: 기립 ────────────────────────────────────────────────────────
    {
        "torso_height": 1.0076,
        "pelvis_height": 0.703,
        "com_sigma": 0.30,
        "upright": 1.0,
        "joints": {
            "left_hip_pitch_joint":   -0.15,
            "right_hip_pitch_joint":  -0.15,
            "left_knee_joint":         0.35,
            "right_knee_joint":        0.35,
            "waist_yaw_joint":         0.0,
            "waist_roll_joint":        0.0,
            "waist_pitch_joint":       0.0,
            "left_ankle_pitch_joint":  -0.2,
            "right_ankle_pitch_joint": -0.2,
            "left_shoulder_pitch_joint":  0.0,
            "right_shoulder_pitch_joint": 0.0,
            "left_shoulder_roll_joint":   0.25,
            "right_shoulder_roll_joint":  -0.25,
            "left_elbow_joint":        1.57,
            "right_elbow_joint":       1.57,
        },
    },
]

_TARGET_TABLE = torch.tensor(
    [[phase["joints"].get(name, 0.0) for name in COMMAND_JOINT_NAMES] for phase in PHASE_TARGETS],
    dtype=torch.float32,
)

_INIT_JOINT_POS: dict[str, float] = {
    "left_hip_pitch_joint":    -0.15,
    "right_hip_pitch_joint":   -0.15,
    "left_knee_joint":          0.35,
    "right_knee_joint":         0.35,
    "left_ankle_pitch_joint":  -0.2,
    "right_ankle_pitch_joint": -0.2,
    "left_shoulder_roll_joint":  0.25,
    "right_shoulder_roll_joint": -0.25,
    "left_elbow_joint":         0.9945,
    "right_elbow_joint":        0.9945,
}

_START_TABLE = torch.tensor(
    [
        [_INIT_JOINT_POS.get(name, 0.0) for name in COMMAND_JOINT_NAMES],
    ] + [
        [PHASE_TARGETS[i]["joints"].get(name, 0.0) for name in COMMAND_JOINT_NAMES]
        for i in range(PHASE_COUNT - 1)
    ],
    dtype=torch.float32,
)

PHASE_SCALAR_STARTS: list[dict] = [
    {"torso_height": 0.15, "pelvis_height": 0.05, "upright": 0.0, "com_sigma": 1.0},
] + [
    {k: PHASE_TARGETS[i][k] for k in ("torso_height", "pelvis_height", "upright", "com_sigma")}
    for i in range(PHASE_COUNT - 1)
]


class JointPoseCommand(CommandTerm):
    """Time-progressing 4-phase get-up command."""

    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        self._num_phases = len(getattr(cfg, "phase_durations", PHASE_DURATIONS))
        self._warmup_s = float(getattr(cfg, "warmup_s", 0.0))
        raw = getattr(cfg, "interp_s", 3.0)
        if isinstance(raw, (int, float)):
            interp_list = [float(raw)] * PHASE_COUNT
        else:
            interp_list = [float(v) for v in raw]
            while len(interp_list) < PHASE_COUNT:
                interp_list.append(interp_list[-1])
        self._interp_s_table = torch.tensor(interp_list, device=self.device)
        self._command = torch.zeros(
            self.num_envs,
            COMMAND_SCALAR_DIM + len(COMMAND_JOINT_NAMES),
            device=self.device,
        )
        self._target_table = _TARGET_TABLE.to(self.device)
        self._start_table = _START_TABLE.to(self.device)
        self._phase_durations = torch.tensor(cfg.phase_durations, device=self.device)
        self._arm_joint_start = next(
            i for i, n in enumerate(COMMAND_JOINT_NAMES) if "shoulder" in n
        )
        self._arm_instant_phases: set[int] = set(getattr(cfg, "arm_instant_phases", []))
        self._phase_end_times = torch.cumsum(self._phase_durations, dim=0)
        self._phase_start_times = torch.cat([torch.zeros(1, device=self.device), self._phase_end_times[:-1]])
        for i in range(PHASE_COUNT):
            self.metrics[f"torso_height_hold_phase{i+1}"] = torch.zeros(self.num_envs, device=self.device)
            self.metrics[f"torso_error_hold_phase{i+1}"] = torch.zeros(self.num_envs, device=self.device)
            self.metrics[f"pelvis_height_hold_phase{i+1}"] = torch.zeros(self.num_envs, device=self.device)
            self.metrics[f"joint_mae_hold_phase{i+1}"] = torch.zeros(self.num_envs, device=self.device)
        self._phase_step_count = torch.zeros(PHASE_COUNT, self.num_envs, device=self.device)
        self._hold_step_count  = torch.zeros(PHASE_COUNT, self.num_envs, device=self.device)
        self._torso_body_idx: int | None = None
        self._pelvis_body_idx: int | None = None
        self._joint_ids_cache: list[int] | None = None
        self._update_command()

    @property
    def command(self) -> torch.Tensor:
        return self._command

    def _update_metrics(self):
        asset = self._env.scene["robot"]
        if self._torso_body_idx is None:
            self._torso_body_idx = next(
                (i for i, n in enumerate(asset.data.body_names) if n == "torso_link"), None
            )
        if self._pelvis_body_idx is None:
            self._pelvis_body_idx = next(
                (i for i, n in enumerate(asset.data.body_names) if n == "pelvis"), None
            )
        if self._joint_ids_cache is None:
            name_to_idx = {n: i for i, n in enumerate(asset.data.joint_names)}
            self._joint_ids_cache = [name_to_idx[n] for n in COMMAND_JOINT_NAMES if n in name_to_idx]

        phase_idx = (self._command[:, COMMAND_PHASE_ID] * PHASE_COUNT - 1).long().clamp(0, PHASE_COUNT - 1)
        for i in range(PHASE_COUNT):
            mask = phase_idx == i
            if not torch.any(mask):
                continue
            self._phase_step_count[i][mask] += 1
            if self._joint_ids_cache:
                target = self._target_table[i].unsqueeze(0)
                hold_mask_i = mask & (self._command[:, COMMAND_PHASE_PROGRESS] >= 1.0)
                if torch.any(hold_mask_i):
                    self._hold_step_count[i][hold_mask_i] += 1
                    hn = self._hold_step_count[i][hold_mask_i]
                    if self._torso_body_idx is not None:
                        torso_zh = asset.data.body_com_pos_w[hold_mask_i, self._torso_body_idx, 2]
                        mh = self.metrics[f"torso_height_hold_phase{i+1}"][hold_mask_i]
                        self.metrics[f"torso_height_hold_phase{i+1}"][hold_mask_i] = mh + (torso_zh - mh) / hn
                        mh = self.metrics[f"torso_error_hold_phase{i+1}"][hold_mask_i]
                        self.metrics[f"torso_error_hold_phase{i+1}"][hold_mask_i] = mh + (torso_zh - PHASE_TARGETS[i]["torso_height"] - mh) / hn
                    if self._pelvis_body_idx is not None:
                        pelvis_zh = asset.data.body_com_pos_w[hold_mask_i, self._pelvis_body_idx, 2]
                        mh = self.metrics[f"pelvis_height_hold_phase{i+1}"][hold_mask_i]
                        self.metrics[f"pelvis_height_hold_phase{i+1}"][hold_mask_i] = mh + (pelvis_zh - mh) / hn
                    actual_h = asset.data.joint_pos[hold_mask_i][:, self._joint_ids_cache]
                    mae_h = torch.abs(actual_h - target).mean(dim=-1)
                    mh = self.metrics[f"joint_mae_hold_phase{i+1}"][hold_mask_i]
                    self.metrics[f"joint_mae_hold_phase{i+1}"][hold_mask_i] = mh + (mae_h - mh) / hn

    def _resample_command(self, env_ids: Sequence[int]):
        self._phase_step_count[:, env_ids] = 0
        self._hold_step_count[:, env_ids] = 0
        self._update_command()

    def _update_command(self):
        elapsed = self._env.episode_length_buf.to(self.device) * self._env.step_dt
        effective_elapsed = (elapsed - self._warmup_s).clamp(min=0.0)
        phase_idx = torch.bucketize(effective_elapsed, self._phase_end_times).clamp(max=self._num_phases - 1)
        phase_start = self._phase_start_times[phase_idx]
        interp_s = self._interp_s_table[phase_idx]
        interp_progress = torch.clamp((effective_elapsed - phase_start) / interp_s, min=0.0, max=1.0)
        interp_smooth = 0.5 * (1.0 - torch.cos(torch.pi * interp_progress ** 2))

        self._command[:, COMMAND_PHASE_ID] = (phase_idx.float() + 1.0) / PHASE_COUNT
        self._command[:, COMMAND_PHASE_PROGRESS] = interp_progress
        for i, target in enumerate(PHASE_TARGETS[:self._num_phases]):
            mask = phase_idx == i
            if not torch.any(mask):
                continue
            t_s = interp_smooth[mask]
            t   = t_s.unsqueeze(-1)
            s = PHASE_SCALAR_STARTS[i]
            self._command[mask, COMMAND_TARGET_TORSO_HEIGHT] = s["torso_height"] + t_s * (target["torso_height"] - s["torso_height"])
            self._command[mask, COMMAND_TARGET_PELVIS_HEIGHT] = s["pelvis_height"] + t_s * (target["pelvis_height"] - s["pelvis_height"])
            self._command[mask, COMMAND_TARGET_UPRIGHT]       = s["upright"]       + t_s * (target["upright"]       - s["upright"])
            self._command[mask, COMMAND_TARGET_COM_SIGMA]     = s["com_sigma"]     + t_s * (target["com_sigma"]     - s["com_sigma"])
            joint_targets = self._start_table[i] + t * (self._target_table[i] - self._start_table[i])
            if i in self._arm_instant_phases:
                arm_s = self._arm_joint_start
                joint_targets[:, arm_s:] = self._target_table[i, arm_s:].unsqueeze(0)
            self._command[mask, COMMAND_JOINT_START:] = joint_targets


@configclass
class JointPoseCommandCfg(CommandTermCfg):
    class_type: type[CommandTerm] = JointPoseCommand
    phase_durations: tuple[float, ...] = PHASE_DURATIONS
    warmup_s: float = 2.0
    interp_s: float | tuple[float, ...] = 3.0
    arm_instant_phases: tuple[int, ...] = ()


# ─── 캐시 ─────────────────────────────────────────────────────────────────────
_joint_ids_cache: dict[int, list[int]] = {}
_torso_id_cache: dict[int, int | None] = {}
_pelvis_id_cache: dict[int, int] = {}
_foot_ids_cache: dict[int, tuple[int, int]] = {}
_support_body_ids_cache: dict[int, list[int]] = {}
_arm_body_ids_cache: dict[int, tuple[int, int, int, int] | None] = {}
_leg_joint_ids_cache: dict[int, list[int]] = {}
_arm_joint_ids_cache: dict[int, list[int]] = {}
_feet_vel_ids_cache: dict[int, tuple[int, int]] = {}

_LEG_JOINT_KEYWORDS = ("hip_yaw", "hip_roll", "hip_pitch", "knee", "ankle_pitch", "ankle_roll")
_ARM_JOINT_KEYWORDS = ("shoulder_pitch", "shoulder_roll", "shoulder_yaw", "elbow")
_KNEE_KEYWORDS = ("knee",)
_ANKLE_PITCH_KEYWORDS = ("ankle_pitch",)
_knee_joint_ids_cache: dict[int, list[int]] = {}
_ankle_pitch_joint_ids_cache: dict[int, list[int]] = {}


def _warmup_scale(env) -> torch.Tensor:
    """Warmup 구간(episode 시작~warmup_s)에는 0, 이후 1을 반환."""
    cmd_term = env.command_manager.get_term("joint_pose")
    warmup_s: float = getattr(cmd_term, "_warmup_s", 0.0)
    if warmup_s <= 0.0:
        return torch.ones(env.num_envs, device=env.device)
    elapsed = env.episode_length_buf.float() * env.step_dt
    return (elapsed >= warmup_s).float()


def _joint_ids(asset) -> list[int]:
    aid = id(asset)
    if aid not in _joint_ids_cache:
        name_to_idx = {name: i for i, name in enumerate(asset.data.joint_names)}
        _joint_ids_cache[aid] = [name_to_idx[name] for name in COMMAND_JOINT_NAMES if name in name_to_idx]
    return _joint_ids_cache[aid]


def _command_joint_targets(env, asset, indices: list[int]) -> torch.Tensor:
    command = env.command_manager.get_command("joint_pose")
    target_by_name = command[:, COMMAND_JOINT_START:]
    command_indices = [COMMAND_JOINT_NAMES.index(asset.data.joint_names[i]) for i in indices]
    return target_by_name[:, command_indices]


def _torso_z(asset) -> torch.Tensor:
    aid = id(asset)
    if aid not in _torso_id_cache:
        _torso_id_cache[aid] = next((i for i, n in enumerate(asset.data.body_names) if n == "torso_link"), None)
    torso_idx = _torso_id_cache[aid]
    return asset.data.root_pos_w[:, 2] if torso_idx is None else asset.data.body_com_pos_w[:, torso_idx, 2]


def _pelvis_z(asset) -> torch.Tensor:
    aid = id(asset)
    if aid not in _pelvis_id_cache:
        pelvis_ids, _ = asset.find_bodies(["pelvis"])
        _pelvis_id_cache[aid] = pelvis_ids[0]
    return asset.data.body_com_pos_w[:, _pelvis_id_cache[aid], 2]


def _feet_midpoint_xy(asset) -> torch.Tensor:
    aid = id(asset)
    if aid not in _foot_ids_cache:
        left_ids, _ = asset.find_bodies(["left_ankle_roll_link"])
        right_ids, _ = asset.find_bodies(["right_ankle_roll_link"])
        _foot_ids_cache[aid] = (left_ids[0], right_ids[0])
    left_id, right_id = _foot_ids_cache[aid]
    return (asset.data.body_com_pos_w[:, left_id, :2] + asset.data.body_com_pos_w[:, right_id, :2]) / 2.0


def _get_group_joint_ids(asset, cache: dict, keywords: tuple[str, ...]) -> list[int]:
    aid = id(asset)
    if aid not in cache:
        name_to_idx = {n: i for i, n in enumerate(asset.data.joint_names)}
        cache[aid] = [
            name_to_idx[n] for n in COMMAND_JOINT_NAMES
            if n in name_to_idx and any(kw in n for kw in keywords)
        ]
    return cache[aid]


def _group_command_targets(env, asset, robot_indices: list[int]) -> torch.Tensor:
    command = env.command_manager.get_command("joint_pose")
    target_by_name = command[:, COMMAND_JOINT_START:]
    cmd_indices = [
        COMMAND_JOINT_NAMES.index(asset.data.joint_names[i])
        for i in robot_indices
    ]
    return target_by_name[:, cmd_indices]


# ─── 보상 함수 (phase_weights 없음, _warmup_scale만 사용) ─────────────────────

def reward_command_joint_pose(
    env,
    sigma: float = 0.75,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    interp_scale: bool = False,
):
    asset = env.scene[asset_cfg.name]
    indices = _joint_ids(asset)
    if not indices:
        return torch.zeros(env.num_envs, device=env.device)
    target = _command_joint_targets(env, asset, indices)
    mse = torch.mean(torch.square(asset.data.joint_pos[:, indices] - target), dim=-1)
    reward = torch.exp(-mse / (sigma ** 2)) * _warmup_scale(env)
    if interp_scale:
        command = env.command_manager.get_command("joint_pose")
        phase_id = (command[:, COMMAND_PHASE_ID] * PHASE_COUNT).round().long().clamp(0, PHASE_COUNT - 1)
        interp_progress = command[:, COMMAND_PHASE_PROGRESS]
        last_phase_mask = phase_id == (PHASE_COUNT - 1)
        reward[last_phase_mask] = reward[last_phase_mask] * interp_progress[last_phase_mask]
    return reward


def penalize_command_joint_deviation(env, max_penalty: float = 2.0, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")):
    asset = env.scene[asset_cfg.name]
    indices = _joint_ids(asset)
    if not indices:
        return torch.zeros(env.num_envs, device=env.device)
    target = _command_joint_targets(env, asset, indices)
    mse = torch.mean(torch.square(asset.data.joint_pos[:, indices] - target), dim=-1)
    return torch.clamp(mse, max=max_penalty)


def penalize_command_leg_deviation(
    env,
    max_penalty: float = 10.0,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    asset = env.scene[asset_cfg.name]
    indices = _get_group_joint_ids(asset, _leg_joint_ids_cache, _LEG_JOINT_KEYWORDS)
    if not indices:
        return torch.zeros(env.num_envs, device=env.device)
    target = _group_command_targets(env, asset, indices)
    mse = torch.mean(torch.square(asset.data.joint_pos[:, indices] - target), dim=-1)
    return torch.clamp(mse, max=max_penalty) * _warmup_scale(env)


def penalize_command_arm_deviation(
    env,
    max_penalty: float = 5.0,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    asset = env.scene[asset_cfg.name]
    indices = _get_group_joint_ids(asset, _arm_joint_ids_cache, _ARM_JOINT_KEYWORDS)
    if not indices:
        return torch.zeros(env.num_envs, device=env.device)
    target = _group_command_targets(env, asset, indices)
    mse = torch.mean(torch.square(asset.data.joint_pos[:, indices] - target), dim=-1)
    return torch.clamp(mse, max=max_penalty) * _warmup_scale(env)


def penalize_command_knee_deviation(
    env,
    max_penalty: float = 5.0,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    asset = env.scene[asset_cfg.name]
    indices = _get_group_joint_ids(asset, _knee_joint_ids_cache, _KNEE_KEYWORDS)
    if not indices:
        return torch.zeros(env.num_envs, device=env.device)
    target = _group_command_targets(env, asset, indices)
    mse = torch.mean(torch.square(asset.data.joint_pos[:, indices] - target), dim=-1)
    return torch.clamp(mse, max=max_penalty) * _warmup_scale(env)


def penalize_command_ankle_pitch_deviation(
    env,
    max_penalty: float = 5.0,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    asset = env.scene[asset_cfg.name]
    indices = _get_group_joint_ids(asset, _ankle_pitch_joint_ids_cache, _ANKLE_PITCH_KEYWORDS)
    if not indices:
        return torch.zeros(env.num_envs, device=env.device)
    target = _group_command_targets(env, asset, indices)
    mse = torch.mean(torch.square(asset.data.joint_pos[:, indices] - target), dim=-1)
    return torch.clamp(mse, max=max_penalty) * _warmup_scale(env)


def reward_command_torso_height(
    env,
    sigma: float = 0.18,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
):
    asset = env.scene[asset_cfg.name]
    command = env.command_manager.get_command("joint_pose")
    error = _torso_z(asset) - command[:, COMMAND_TARGET_TORSO_HEIGHT]
    return torch.exp(-torch.square(error) / (sigma ** 2)) * _warmup_scale(env)


def reward_command_pelvis_height(
    env,
    sigma: float = 0.16,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
):
    asset = env.scene[asset_cfg.name]
    command = env.command_manager.get_command("joint_pose")
    error = _pelvis_z(asset) - command[:, COMMAND_TARGET_PELVIS_HEIGHT]
    return torch.exp(-torch.square(error) / (sigma ** 2)) * _warmup_scale(env)


def reward_command_upright(
    env,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
):
    asset = env.scene[asset_cfg.name]
    command = env.command_manager.get_command("joint_pose")
    upright = torch.clamp(-asset.data.projected_gravity_b[:, 2], min=0.0, max=1.0)
    target = command[:, COMMAND_TARGET_UPRIGHT]
    # 타겟 이상이면 최대 보상(1.0), 미만이면 부족분에 비례해 감소
    deficit = torch.clamp(target - upright, min=0.0)
    return torch.exp(-torch.square(deficit) / 0.20) * _warmup_scale(env)


def reward_command_com_over_feet(
    env,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
):
    asset = env.scene[asset_cfg.name]
    command = env.command_manager.get_command("joint_pose")
    pelvis_xy = asset.data.root_pos_w[:, :2]
    dist = torch.norm(pelvis_xy - _feet_midpoint_xy(asset), dim=-1)
    sigma = torch.clamp(command[:, COMMAND_TARGET_COM_SIGMA], min=0.15)
    return torch.exp(-dist / sigma) * _warmup_scale(env)


def reward_feet_contact_soft(
    env,
    min_force: float = 10.0,
    sensor_cfg: SceneEntityCfg = SceneEntityCfg("feet_contact"),
):
    sensor = env.scene.sensors[sensor_cfg.name]
    forces_norm = torch.norm(sensor.data.net_forces_w, dim=-1)
    return (forces_norm > min_force).float().mean(dim=-1) * _warmup_scale(env)


def reward_feet_flat(
    env,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    asset = env.scene[asset_cfg.name]
    aid = id(asset)
    if aid not in _foot_ids_cache:
        left_ids, _ = asset.find_bodies(["left_ankle_roll_link"])
        right_ids, _ = asset.find_bodies(["right_ankle_roll_link"])
        _foot_ids_cache[aid] = (left_ids[0], right_ids[0])
    left_id, right_id = _foot_ids_cache[aid]
    l_quat = asset.data.body_quat_w[:, left_id, :]
    r_quat = asset.data.body_quat_w[:, right_id, :]
    local_z = torch.zeros(env.num_envs, 3, device=env.device)
    local_z[:, 2] = 1.0
    l_flatness = quat_apply(l_quat, local_z)[:, 2]
    r_flatness = quat_apply(r_quat, local_z)[:, 2]
    return ((l_flatness + r_flatness) / 2.0).clamp(min=0.0) * _warmup_scale(env)


def penalize_arm_ground_support(
    env,
    min_height: float = 0.16,
    delay_s: float = 2.5,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
):
    elapsed = env.episode_length_buf * env.step_dt
    gate = (elapsed > delay_s).float()
    asset = env.scene[asset_cfg.name]
    aid = id(asset)
    if aid not in _support_body_ids_cache:
        ids = [
            i for i, name in enumerate(asset.data.body_names)
            if ("hand" in name or "elbow" in name) and name.endswith("_link")
        ]
        _support_body_ids_cache[aid] = ids
    ids = _support_body_ids_cache[aid]
    if not ids:
        return torch.zeros(env.num_envs, device=env.device)
    heights = asset.data.body_com_pos_w[:, ids, 2]
    return torch.sum(torch.square(torch.clamp(min_height - heights, min=0.0)), dim=-1) * gate * _warmup_scale(env)


def penalize_feet_spread(
    env,
    max_xy_dist: float = 0.55,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
):
    asset = env.scene[asset_cfg.name]
    aid = id(asset)
    if aid not in _foot_ids_cache:
        left_ids, _ = asset.find_bodies(["left_ankle_roll_link"])
        right_ids, _ = asset.find_bodies(["right_ankle_roll_link"])
        _foot_ids_cache[aid] = (left_ids[0], right_ids[0])
    left_id, right_id = _foot_ids_cache[aid]
    dist = torch.norm(asset.data.body_pos_w[:, left_id, :2] - asset.data.body_pos_w[:, right_id, :2], dim=-1)
    return torch.square(torch.clamp(dist - max_xy_dist, min=0.0))


def penalize_lin_vel_xy_l2(
    env,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    asset = env.scene[asset_cfg.name]
    return torch.sum(torch.square(asset.data.root_lin_vel_w[:, :2]), dim=1) * _warmup_scale(env)


def penalize_ang_vel_xy_l2(
    env,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    asset = env.scene[asset_cfg.name]
    return torch.sum(torch.square(asset.data.root_ang_vel_b[:, :2]), dim=1) * _warmup_scale(env)


def action_rate_l2(env) -> torch.Tensor:
    return torch.sum(torch.square(env.action_manager.action - env.action_manager.prev_action), dim=1) * _warmup_scale(env)


def penalize_action_l2_clipped(env, max_penalty: float = 50.0):
    penalty = torch.sum(torch.square(env.action_manager.action), dim=1)
    return torch.clamp(penalty, max=max_penalty)


def penalize_base_roll(
    env,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    asset = env.scene[asset_cfg.name]
    return torch.abs(asset.data.projected_gravity_b[:, 1]) * _warmup_scale(env)


def penalize_hip_roll_yaw(
    env,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    asset = env.scene[asset_cfg.name]
    target_indices = [i for i, n in enumerate(asset.data.joint_names) if "hip_roll" in n or "hip_yaw" in n]
    if not target_indices:
        return torch.zeros(env.num_envs, device=env.device)
    return torch.sum(torch.square(asset.data.joint_pos[:, target_indices]), dim=-1) * _warmup_scale(env)


def penalize_ang_vel_z_l2(
    env,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    asset = env.scene[asset_cfg.name]
    return torch.square(asset.data.root_ang_vel_b[:, 2]) * _warmup_scale(env)


def penalize_feet_off_ground(
    env,
    min_force: float = 1.0,
    sensor_cfg: SceneEntityCfg = SceneEntityCfg("feet_contact"),
) -> torch.Tensor:
    sensor = env.scene.sensors[sensor_cfg.name]
    forces_norm = torch.norm(sensor.data.net_forces_w, dim=-1)
    no_contact = (forces_norm < min_force).float()
    return no_contact.mean(dim=-1) * _warmup_scale(env)


def penalize_arm_body_penetration(
    env,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    asset = env.scene[asset_cfg.name]
    aid = id(asset)
    if aid not in _arm_body_ids_cache:
        names = list(asset.data.body_names)
        l_elbow = [i for i, n in enumerate(names) if "left" in n and "elbow" in n]
        r_elbow = [i for i, n in enumerate(names) if "right" in n and "elbow" in n]
        l_hip   = [i for i, n in enumerate(names) if "left" in n and "hip" in n]
        r_hip   = [i for i, n in enumerate(names) if "right" in n and "hip" in n]
        if not (l_elbow and r_elbow and l_hip and r_hip):
            print(f"[WARN] penalize_arm_body_penetration: body not found. bodies={names}")
            _arm_body_ids_cache[aid] = None
        else:
            _arm_body_ids_cache[aid] = (l_elbow[-1], r_elbow[-1], l_hip[0], r_hip[0])
    if _arm_body_ids_cache[aid] is None:
        return torch.zeros(env.num_envs, device=env.device)
    l_ei, r_ei, l_hi, r_hi = _arm_body_ids_cache[aid]
    p = asset.data.body_pos_w
    penalty = (
        torch.square(torch.clamp(p[:, l_hi, 1] - p[:, l_ei, 1], min=0.0)) +
        torch.square(torch.clamp(p[:, r_ei, 1] - p[:, r_hi, 1], min=0.0))
    )
    return penalty * _warmup_scale(env)


def penalize_low_torso_height(
    env,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
):
    asset = env.scene[asset_cfg.name]
    command = env.command_manager.get_command("joint_pose")
    deficit = torch.clamp(command[:, COMMAND_TARGET_TORSO_HEIGHT] - _torso_z(asset), min=0.0)
    return deficit * _warmup_scale(env)


def penalize_high_pelvis_height(
    env,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
):
    """목표 pelvis 높이보다 높을 때 선형 패널티."""
    asset = env.scene[asset_cfg.name]
    command = env.command_manager.get_command("joint_pose")
    excess = torch.clamp(_pelvis_z(asset) - command[:, COMMAND_TARGET_PELVIS_HEIGHT], min=0.0)
    return excess * _warmup_scale(env)


def penalize_feet_xy_vel(
    env,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    asset = env.scene[asset_cfg.name]
    aid = id(asset)
    if aid not in _feet_vel_ids_cache:
        left_ids, _  = asset.find_bodies(["left_ankle_roll_link"])
        right_ids, _ = asset.find_bodies(["right_ankle_roll_link"])
        _feet_vel_ids_cache[aid] = (left_ids[0], right_ids[0])
    l_id, r_id = _feet_vel_ids_cache[aid]
    left_vel  = asset.data.body_lin_vel_w[:, l_id, :2]
    right_vel = asset.data.body_lin_vel_w[:, r_id, :2]
    penalty = torch.sum(torch.square(left_vel), dim=-1) + torch.sum(torch.square(right_vel), dim=-1)
    return penalty * _warmup_scale(env)
