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
    # torso COM z=0.3603, pelvis COM z=0.0731  (Isaac Sim 실측)
    {
        "torso_height": 0.3603,
        "pelvis_height": 0.0731,
        "upright": 0.35,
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
    # torso COM z=0.3542, pelvis COM z=0.0720  (Isaac Sim 실측)
    {
        "torso_height": 0.3542,
        "pelvis_height": 0.0720,
        "upright": 0.50,
        "com_sigma": 0.65,
        "joints": {
            "left_hip_pitch_joint":   -2.4,
            "right_hip_pitch_joint":  -2.4,
            "left_knee_joint":         2.8,
            "right_knee_joint":        2.8,
            "waist_yaw_joint":         0.0,
            "waist_roll_joint":        0.0,
            "waist_pitch_joint":       0.0,
            "left_ankle_pitch_joint":  -0.03,
            "right_ankle_pitch_joint": -0.03,
            "left_shoulder_pitch_joint":  1.09,
            "right_shoulder_pitch_joint": 1.09,
            "left_shoulder_roll_joint":   0.3,
            "right_shoulder_roll_joint":  -0.3,
            "left_elbow_joint":        1.57,
            "right_elbow_joint":       1.57,
        },
    },
    # ── Phase 3: 무릎 세우기 ────────────────────────────────────────────────
    # torso COM z=0.4060, pelvis COM z=0.1486  (Isaac Sim 실측)
    {
        "torso_height": 0.4060,
        "pelvis_height": 0.1486,
        "upright": 0.75,
        "com_sigma": 0.40,
        "joints": {
            "left_hip_pitch_joint":   -2.4,
            "right_hip_pitch_joint":  -2.4,
            "left_knee_joint":         2.80,
            "right_knee_joint":        2.80,
            "waist_yaw_joint":         0.0,
            "waist_roll_joint":        0.0,
            "waist_pitch_joint":       0.0,
            "left_ankle_pitch_joint":  -0.53,
            "right_ankle_pitch_joint": -0.53,
            "left_shoulder_pitch_joint":  0.4,
            "right_shoulder_pitch_joint": 0.4,
            "left_shoulder_roll_joint":   0.3,
            "right_shoulder_roll_joint":  -0.3,
            "left_elbow_joint":        1.57,
            "right_elbow_joint":       1.57,
        },
    },
    # ── Phase 4: 기립 ────────────────────────────────────────────────────────
    # torso COM z=1.0076, pelvis COM z=0.7043  (Isaac Sim 실측)
    {
        "torso_height": 1.0076,
        "pelvis_height": 0.7043,
        "upright": 0.95,
        "com_sigma": 0.30,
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


class JointPoseCommand(CommandTerm):
    """Time-progressing 4-phase get-up command."""

    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        self._num_phases = len(getattr(cfg, "phase_durations", PHASE_DURATIONS))
        self._warmup_s = float(getattr(cfg, "warmup_s", 0.0))
        self._start_phase_idx = int(getattr(cfg, "start_phase_idx", 0))
        self._command = torch.zeros(
            self.num_envs,
            COMMAND_SCALAR_DIM + len(COMMAND_JOINT_NAMES),
            device=self.device,
        )
        self._target_table = _TARGET_TABLE.to(self.device)
        self._phase_durations = torch.tensor(cfg.phase_durations, device=self.device)
        self._phase_end_times = torch.cumsum(self._phase_durations, dim=0)
        self._phase_start_times = torch.cat([torch.zeros(1, device=self.device), self._phase_end_times[:-1]])
        for i in range(PHASE_COUNT):
            self.metrics[f"torso_height_phase{i+1}"] = torch.zeros(self.num_envs, device=self.device)
            self.metrics[f"torso_error_phase{i+1}"] = torch.zeros(self.num_envs, device=self.device)
            self.metrics[f"pelvis_height_phase{i+1}"] = torch.zeros(self.num_envs, device=self.device)
            self.metrics[f"joint_mae_phase{i+1}"] = torch.zeros(self.num_envs, device=self.device)
        # 에피소드 내 running mean 계산용 step count [PHASE_COUNT, num_envs]
        self._phase_step_count = torch.zeros(PHASE_COUNT, self.num_envs, device=self.device)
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
            n = self._phase_step_count[i][mask]  # [n_masked]
            if self._torso_body_idx is not None:
                torso_z = asset.data.body_com_pos_w[mask, self._torso_body_idx, 2]
                m = self.metrics[f"torso_height_phase{i+1}"][mask]
                self.metrics[f"torso_height_phase{i+1}"][mask] = m + (torso_z - m) / n
                m = self.metrics[f"torso_error_phase{i+1}"][mask]
                self.metrics[f"torso_error_phase{i+1}"][mask] = m + (torso_z - PHASE_TARGETS[i]["torso_height"] - m) / n
            if self._pelvis_body_idx is not None:
                pelvis_z = asset.data.body_com_pos_w[mask, self._pelvis_body_idx, 2]
                m = self.metrics[f"pelvis_height_phase{i+1}"][mask]
                self.metrics[f"pelvis_height_phase{i+1}"][mask] = m + (pelvis_z - m) / n
            if self._joint_ids_cache:
                actual = asset.data.joint_pos[mask][:, self._joint_ids_cache]
                target = self._target_table[i].unsqueeze(0)
                mae = torch.abs(actual - target).mean(dim=-1)
                m = self.metrics[f"joint_mae_phase{i+1}"][mask]
                self.metrics[f"joint_mae_phase{i+1}"][mask] = m + (mae - m) / n

    def _resample_command(self, env_ids: Sequence[int]):
        # 에피소드 종료 시 count 초기화 (metrics는 베이스 클래스 reset()이 0으로 초기화)
        self._phase_step_count[:, env_ids] = 0
        self._update_command()

    def _update_command(self):
        elapsed = self._env.episode_length_buf.to(self.device) * self._env.step_dt
        # warmup_s 동안은 페이즈 타이머를 진행하지 않음
        effective_elapsed = (elapsed - self._warmup_s).clamp(min=0.0)
        phase_idx = torch.bucketize(effective_elapsed, self._phase_end_times).clamp(max=self._num_phases - 1)
        phase_start = self._phase_start_times[phase_idx]
        phase_duration = self._phase_durations[phase_idx]
        phase_progress = torch.clamp((effective_elapsed - phase_start) / phase_duration, min=0.0, max=1.0)

        # Phase ID는 항상 PHASE_COUNT=4 기준으로 정규화 (커리큘럼 resume 시 일관성 유지)
        # start_phase_idx 오프셋을 더해 실제 phase 번호로 변환
        self._command[:, COMMAND_PHASE_ID] = (phase_idx.float() + 1.0 + self._start_phase_idx) / PHASE_COUNT
        self._command[:, COMMAND_PHASE_PROGRESS] = phase_progress
        for i, target in enumerate(PHASE_TARGETS[self._start_phase_idx:self._start_phase_idx + self._num_phases]):
            mask = phase_idx == i
            if not torch.any(mask):
                continue
            self._command[mask, COMMAND_TARGET_TORSO_HEIGHT] = target["torso_height"]
            self._command[mask, COMMAND_TARGET_PELVIS_HEIGHT] = target["pelvis_height"]
            self._command[mask, COMMAND_TARGET_UPRIGHT] = target["upright"]
            self._command[mask, COMMAND_TARGET_COM_SIGMA] = target["com_sigma"]
            self._command[mask, COMMAND_JOINT_START:] = self._target_table[self._start_phase_idx + i]


@configclass
class JointPoseCommandCfg(CommandTermCfg):
    class_type: type[CommandTerm] = JointPoseCommand
    phase_durations: tuple[float, ...] = PHASE_DURATIONS
    warmup_s: float = 0.0  # 에피소드 시작 후 이 시간(초) 동안 보상·페이즈 타이머 정지
    start_phase_idx: int = 0  # PHASE_TARGETS 시작 인덱스 (0=Phase1, 1=Phase2, ...)


_joint_ids_cache: dict[int, list[int]] = {}
_torso_id_cache: dict[int, int | None] = {}
_pelvis_id_cache: dict[int, int] = {}
_foot_ids_cache: dict[int, tuple[int, int]] = {}
_support_body_ids_cache: dict[int, list[int]] = {}
_hip_knee_ids_cache: dict[int, tuple[list[int], list[int], list[int]]] = {}
_arm_body_ids_cache: dict[int, tuple[int, int, int, int] | None] = {}
_leg_joint_ids_cache: dict[int, list[int]] = {}
_arm_joint_ids_cache: dict[int, list[int]] = {}

_LEG_JOINT_KEYWORDS = ("hip_yaw", "hip_roll", "hip_pitch", "knee", "ankle_pitch", "ankle_roll")
_ARM_JOINT_KEYWORDS = ("shoulder_pitch", "shoulder_roll", "shoulder_yaw", "elbow")
_KNEE_KEYWORDS = ("knee",)
_ANKLE_PITCH_KEYWORDS = ("ankle_pitch",)
_knee_joint_ids_cache: dict[int, list[int]] = {}
_ankle_pitch_joint_ids_cache: dict[int, list[int]] = {}


def _phase_scale(env, phase_weights: tuple[float, ...]) -> torch.Tensor:
    phase_id_norm = env.command_manager.get_command("joint_pose")[:, COMMAND_PHASE_ID]
    phase_idx = (phase_id_norm * PHASE_COUNT - 1).round().long().clamp(0, PHASE_COUNT - 1)
    w = torch.tensor(phase_weights, dtype=torch.float32, device=env.device)
    scale = w[phase_idx]
    # warmup 중에는 보상 0 (모든 phase_weighted 보상 무효화)
    cmd_term = env.command_manager.get_term("joint_pose")
    warmup_s: float = getattr(cmd_term, "_warmup_s", 0.0)
    if warmup_s > 0.0:
        elapsed = env.episode_length_buf.float() * env.step_dt
        scale = scale * (elapsed >= warmup_s).float()
    return scale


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


def reward_command_joint_pose(
    env,
    sigma: float = 0.75,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    phase_weights: tuple[float, ...] = (1.0, 1.0, 1.0, 1.0),
):
    asset = env.scene[asset_cfg.name]
    indices = _joint_ids(asset)
    if not indices:
        return torch.zeros(env.num_envs, device=env.device)
    target = _command_joint_targets(env, asset, indices)
    mse = torch.mean(torch.square(asset.data.joint_pos[:, indices] - target), dim=-1)
    return torch.exp(-mse / (sigma ** 2)) * _phase_scale(env, phase_weights)


def penalize_command_joint_deviation(env, max_penalty: float = 2.0, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")):
    asset = env.scene[asset_cfg.name]
    indices = _joint_ids(asset)
    if not indices:
        return torch.zeros(env.num_envs, device=env.device)
    target = _command_joint_targets(env, asset, indices)
    mse = torch.mean(torch.square(asset.data.joint_pos[:, indices] - target), dim=-1)
    return torch.clamp(mse, max=max_penalty)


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


def penalize_command_leg_deviation(
    env,
    max_penalty: float = 10.0,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    phase_weights: tuple[float, ...] = (1.0, 1.0, 1.0, 1.0),
) -> torch.Tensor:
    """Penalize leg joint deviation from command targets (hip/knee/ankle)."""
    asset = env.scene[asset_cfg.name]
    indices = _get_group_joint_ids(asset, _leg_joint_ids_cache, _LEG_JOINT_KEYWORDS)
    if not indices:
        return torch.zeros(env.num_envs, device=env.device)
    target = _group_command_targets(env, asset, indices)
    mse = torch.mean(torch.square(asset.data.joint_pos[:, indices] - target), dim=-1)
    return torch.clamp(mse, max=max_penalty) * _phase_scale(env, phase_weights)


def penalize_command_arm_deviation(
    env,
    max_penalty: float = 5.0,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    phase_weights: tuple[float, ...] = (1.0, 1.0, 1.0, 1.0),
) -> torch.Tensor:
    """Penalize arm joint deviation from command targets (shoulder/elbow)."""
    asset = env.scene[asset_cfg.name]
    indices = _get_group_joint_ids(asset, _arm_joint_ids_cache, _ARM_JOINT_KEYWORDS)
    if not indices:
        return torch.zeros(env.num_envs, device=env.device)
    target = _group_command_targets(env, asset, indices)
    mse = torch.mean(torch.square(asset.data.joint_pos[:, indices] - target), dim=-1)
    return torch.clamp(mse, max=max_penalty) * _phase_scale(env, phase_weights)


def penalize_command_knee_deviation(
    env,
    max_penalty: float = 5.0,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    phase_weights: tuple[float, ...] = (1.0, 1.0, 1.0, 1.0),
) -> torch.Tensor:
    """Penalize knee joint deviation from command targets."""
    asset = env.scene[asset_cfg.name]
    indices = _get_group_joint_ids(asset, _knee_joint_ids_cache, _KNEE_KEYWORDS)
    if not indices:
        return torch.zeros(env.num_envs, device=env.device)
    target = _group_command_targets(env, asset, indices)
    mse = torch.mean(torch.square(asset.data.joint_pos[:, indices] - target), dim=-1)
    return torch.clamp(mse, max=max_penalty) * _phase_scale(env, phase_weights)


def penalize_command_ankle_pitch_deviation(
    env,
    max_penalty: float = 5.0,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    phase_weights: tuple[float, ...] = (1.0, 1.0, 1.0, 1.0),
) -> torch.Tensor:
    """Penalize ankle_pitch joint deviation from command targets."""
    asset = env.scene[asset_cfg.name]
    indices = _get_group_joint_ids(asset, _ankle_pitch_joint_ids_cache, _ANKLE_PITCH_KEYWORDS)
    if not indices:
        return torch.zeros(env.num_envs, device=env.device)
    target = _group_command_targets(env, asset, indices)
    mse = torch.mean(torch.square(asset.data.joint_pos[:, indices] - target), dim=-1)
    return torch.clamp(mse, max=max_penalty) * _phase_scale(env, phase_weights)


def reward_command_torso_height(
    env,
    sigma: float = 0.18,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    phase_weights: tuple[float, ...] = (1.0, 1.0, 1.0, 1.0),
):
    asset = env.scene[asset_cfg.name]
    command = env.command_manager.get_command("joint_pose")
    error = _torso_z(asset) - command[:, COMMAND_TARGET_TORSO_HEIGHT]
    return torch.exp(-torch.square(error) / (sigma ** 2)) * _phase_scale(env, phase_weights)


def reward_command_pelvis_height(
    env,
    sigma: float = 0.16,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    phase_weights: tuple[float, ...] = (1.0, 1.0, 1.0, 1.0),
):
    asset = env.scene[asset_cfg.name]
    command = env.command_manager.get_command("joint_pose")
    error = _pelvis_z(asset) - command[:, COMMAND_TARGET_PELVIS_HEIGHT]
    return torch.exp(-torch.square(error) / (sigma ** 2)) * _phase_scale(env, phase_weights)


def reward_command_upright(
    env,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    phase_weights: tuple[float, ...] = (1.0, 1.0, 1.0, 1.0),
):
    asset = env.scene[asset_cfg.name]
    command = env.command_manager.get_command("joint_pose")
    upright = torch.clamp(-asset.data.projected_gravity_b[:, 2], min=0.0, max=1.0)
    target = command[:, COMMAND_TARGET_UPRIGHT]
    return torch.exp(-torch.square(upright - target) / 0.20) * _phase_scale(env, phase_weights)


def reward_command_com_over_feet(
    env,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    phase_weights: tuple[float, ...] = (1.0, 1.0, 1.0, 1.0),
):
    asset = env.scene[asset_cfg.name]
    command = env.command_manager.get_command("joint_pose")
    pelvis_xy = asset.data.root_pos_w[:, :2]
    dist = torch.norm(pelvis_xy - _feet_midpoint_xy(asset), dim=-1)
    sigma = torch.clamp(command[:, COMMAND_TARGET_COM_SIGMA], min=0.15)
    return torch.exp(-dist / sigma) * _phase_scale(env, phase_weights)


def reward_feet_contact_soft(
    env,
    min_force: float = 10.0,
    sensor_cfg: SceneEntityCfg = SceneEntityCfg("feet_contact"),
    phase_weights: tuple[float, ...] = (1.0, 1.0, 1.0, 1.0),
):
    sensor = env.scene.sensors[sensor_cfg.name]
    forces_norm = torch.norm(sensor.data.net_forces_w, dim=-1)
    return (forces_norm > min_force).float().mean(dim=-1) * _phase_scale(env, phase_weights)


def reward_feet_flat(
    env,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    phase_weights: tuple[float, ...] = (1.0, 1.0, 1.0, 1.0),
) -> torch.Tensor:
    """Reward feet sole parallel to ground (foot local Z aligned with world Z)."""
    asset = env.scene[asset_cfg.name]
    aid = id(asset)
    if aid not in _foot_ids_cache:
        left_ids, _ = asset.find_bodies(["left_ankle_roll_link"])
        right_ids, _ = asset.find_bodies(["right_ankle_roll_link"])
        _foot_ids_cache[aid] = (left_ids[0], right_ids[0])
    left_id, right_id = _foot_ids_cache[aid]
    l_quat = asset.data.body_quat_w[:, left_id, :]   # [N, 4]
    r_quat = asset.data.body_quat_w[:, right_id, :]
    local_z = torch.zeros(env.num_envs, 3, device=env.device)
    local_z[:, 2] = 1.0
    # foot local Z in world frame — Z component = cos(tilt), 1.0 = flat
    l_flatness = quat_apply(l_quat, local_z)[:, 2]
    r_flatness = quat_apply(r_quat, local_z)[:, 2]
    return ((l_flatness + r_flatness) / 2.0).clamp(min=0.0) * _phase_scale(env, phase_weights)


def penalize_arm_ground_support(
    env,
    min_height: float = 0.16,
    delay_s: float = 2.5,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    phase_weights: tuple[float, ...] = (1.0, 1.0, 1.0, 1.0),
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
    return torch.sum(torch.square(torch.clamp(min_height - heights, min=0.0)), dim=-1) * gate * _phase_scale(env, phase_weights)


def penalize_feet_spread(
    env,
    max_xy_dist: float = 0.55,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    phase_weights: tuple[float, ...] = (1.0, 1.0, 1.0, 1.0),
):
    asset = env.scene[asset_cfg.name]
    aid = id(asset)
    if aid not in _foot_ids_cache:
        left_ids, _ = asset.find_bodies(["left_ankle_roll_link"])
        right_ids, _ = asset.find_bodies(["right_ankle_roll_link"])
        _foot_ids_cache[aid] = (left_ids[0], right_ids[0])
    left_id, right_id = _foot_ids_cache[aid]
    dist = torch.norm(asset.data.body_pos_w[:, left_id, :2] - asset.data.body_pos_w[:, right_id, :2], dim=-1)
    return torch.square(torch.clamp(dist - max_xy_dist, min=0.0)) * _phase_scale(env, phase_weights)


def penalize_lin_vel_xy_l2(
    env,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    phase_weights: tuple[float, ...] = (1.0, 1.0, 1.0, 1.0),
) -> torch.Tensor:
    asset = env.scene[asset_cfg.name]
    return torch.sum(torch.square(asset.data.root_lin_vel_w[:, :2]), dim=1) * _phase_scale(env, phase_weights)


def penalize_ang_vel_xy_l2(
    env,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    phase_weights: tuple[float, ...] = (1.0, 1.0, 1.0, 1.0),
) -> torch.Tensor:
    asset = env.scene[asset_cfg.name]
    return torch.sum(torch.square(asset.data.root_ang_vel_b[:, :2]), dim=1) * _phase_scale(env, phase_weights)


def penalize_joint_torques_l2(
    env,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    phase_weights: tuple[float, ...] = (1.0, 1.0, 1.0, 1.0),
) -> torch.Tensor:
    asset = env.scene[asset_cfg.name]
    return torch.sum(torch.square(asset.data.applied_torque[:, asset_cfg.joint_ids]), dim=1) * _phase_scale(env, phase_weights)


def penalize_joint_acc_l2(
    env,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    phase_weights: tuple[float, ...] = (1.0, 1.0, 1.0, 1.0),
) -> torch.Tensor:
    asset = env.scene[asset_cfg.name]
    return torch.sum(torch.square(asset.data.joint_acc[:, asset_cfg.joint_ids]), dim=1) * _phase_scale(env, phase_weights)


def penalize_joint_vel_l2(
    env,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    phase_weights: tuple[float, ...] = (1.0, 1.0, 1.0, 1.0),
) -> torch.Tensor:
    asset = env.scene[asset_cfg.name]
    return torch.sum(torch.square(asset.data.joint_vel[:, asset_cfg.joint_ids]), dim=1) * _phase_scale(env, phase_weights)


def penalize_action_rate_l2_clipped(env):
    return torch.sum(torch.square(env.action_manager.action - env.action_manager.prev_action), dim=1)


def action_rate_l2(
    env,
    phase_weights: tuple[float, ...] = (1.0, 1.0, 1.0, 1.0),
) -> torch.Tensor:
    return torch.sum(torch.square(env.action_manager.action - env.action_manager.prev_action), dim=1) * _phase_scale(env, phase_weights)


def penalize_action_l2_clipped(env, max_penalty: float = 50.0):
    penalty = torch.sum(torch.square(env.action_manager.action), dim=1)
    return torch.clamp(penalty, max=max_penalty)


def penalize_base_roll(
    env,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    phase_weights: tuple[float, ...] = (1.0, 1.0, 1.0, 1.0),
) -> torch.Tensor:
    """Penalize lateral (left-right) roll of the base via gravity y-component."""
    asset = env.scene[asset_cfg.name]
    return torch.abs(asset.data.projected_gravity_b[:, 1]) * _phase_scale(env, phase_weights)


def penalize_hip_roll_yaw(
    env,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    phase_weights: tuple[float, ...] = (1.0, 1.0, 1.0, 1.0),
) -> torch.Tensor:
    """Penalize hip_roll and hip_yaw deviation from zero (anti-split)."""
    asset = env.scene[asset_cfg.name]
    target_indices = [i for i, n in enumerate(asset.data.joint_names) if "hip_roll" in n or "hip_yaw" in n]
    if not target_indices:
        return torch.zeros(env.num_envs, device=env.device)
    return torch.sum(torch.square(asset.data.joint_pos[:, target_indices]), dim=-1) * _phase_scale(env, phase_weights)


def penalize_ang_vel_z_l2(
    env,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    phase_weights: tuple[float, ...] = (1.0, 1.0, 1.0, 1.0),
) -> torch.Tensor:
    """Penalize z-axis (yaw) angular velocity of the base."""
    asset = env.scene[asset_cfg.name]
    return torch.square(asset.data.root_ang_vel_b[:, 2]) * _phase_scale(env, phase_weights)


def penalize_feet_off_ground(
    env,
    min_force: float = 1.0,
    sensor_cfg: SceneEntityCfg = SceneEntityCfg("feet_contact"),
    phase_weights: tuple[float, ...] = (0.0, 0.0, 1.0, 1.0),
) -> torch.Tensor:
    """Penalize fraction of feet not in contact with the ground."""
    sensor = env.scene.sensors[sensor_cfg.name]
    forces_norm = torch.norm(sensor.data.net_forces_w, dim=-1)  # [N, num_feet]
    no_contact = (forces_norm < min_force).float()
    return no_contact.mean(dim=-1) * _phase_scale(env, phase_weights)


def penalize_arm_body_penetration(
    env,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    phase_weights: tuple[float, ...] = (1.0, 1.0, 1.0, 1.0),
) -> torch.Tensor:
    """Penalize elbow crossing inside the hip Y boundary (arm penetrating body)."""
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
            # 가장 끝 링크(distal) 사용
            _arm_body_ids_cache[aid] = (l_elbow[-1], r_elbow[-1], l_hip[0], r_hip[0])
    if _arm_body_ids_cache[aid] is None:
        return torch.zeros(env.num_envs, device=env.device)
    l_ei, r_ei, l_hi, r_hi = _arm_body_ids_cache[aid]
    p = asset.data.body_pos_w
    # +Y = left side: left elbow must be >= left hip Y, right elbow <= right hip Y
    penalty = (
        torch.square(torch.clamp(p[:, l_hi, 1] - p[:, l_ei, 1], min=0.0)) +
        torch.square(torch.clamp(p[:, r_ei, 1] - p[:, r_hi, 1], min=0.0))
    )
    return penalty * _phase_scale(env, phase_weights)

def reward_pelvis_height_progress(
    env,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    phase_weights: tuple[float, ...] = (0.0, 0.0, 0.0, 1.0),
) -> torch.Tensor:
    """선형 보상: 현재 pelvis 높이 / 목표 높이 비율.

    Gaussian 보상과 달리 Phase 3(0.15m)부터 Phase 4 목표(0.7m)까지
    모든 구간에서 연속적인 gradient를 제공해 고관절·무릎 신전을 유도.
    """
    asset = env.scene[asset_cfg.name]
    command = env.command_manager.get_command("joint_pose")
    target_z = command[:, COMMAND_TARGET_PELVIS_HEIGHT].clamp(min=0.01)
    current_z = _pelvis_z(asset)
    ratio = torch.clamp(current_z / target_z, min=0.0, max=1.0)
    return ratio * _phase_scale(env, phase_weights)


def reward_hip_knee_extension_progress(
    env,
    hip_max_dev: float = 2.35,
    knee_max_dev: float = 2.45,
    ankle_max_dev: float = 0.33,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    phase_weights: tuple[float, ...] = (0.0, 0.0, 0.0, 1.0),
) -> torch.Tensor:
    """고관절·무릎·발목의 Phase 4 목표 접근도 선형 보상.

    세 관절 그룹 각각의 progress를 mean으로 집계.
    → 각 관절이 Phase 4 각도값을 향해 지속적으로 gradient를 받음.
    hip_max_dev=2.35:   Phase3(-2.5)→Phase4(-0.15)
    knee_max_dev=2.45:  Phase3(2.8)→Phase4(0.35)
    ankle_max_dev=0.33: Phase3(-0.53)→Phase4(-0.2)
    """
    asset = env.scene[asset_cfg.name]
    aid = id(asset)
    if aid not in _hip_knee_ids_cache:
        name_to_idx = {n: i for i, n in enumerate(asset.data.joint_names)}
        hip_ids = [name_to_idx[n] for n in ["left_hip_pitch_joint", "right_hip_pitch_joint"] if n in name_to_idx]
        knee_ids = [name_to_idx[n] for n in ["left_knee_joint", "right_knee_joint"] if n in name_to_idx]
        ankle_ids = [name_to_idx[n] for n in ["left_ankle_pitch_joint", "right_ankle_pitch_joint"] if n in name_to_idx]
        _hip_knee_ids_cache[aid] = (hip_ids, knee_ids, ankle_ids)
    hip_ids, knee_ids, ankle_ids = _hip_knee_ids_cache[aid]

    def _group_progress(ids: list[int], max_dev: float) -> torch.Tensor:
        target = _command_joint_targets(env, asset, ids)
        current = asset.data.joint_pos[:, ids]
        deviation = torch.abs(current - target)
        return torch.clamp(1.0 - deviation / max_dev, min=0.0, max=1.0).mean(dim=-1)

    hip_prog = _group_progress(hip_ids, hip_max_dev)
    knee_prog = _group_progress(knee_ids, knee_max_dev)
    ankle_prog = _group_progress(ankle_ids, ankle_max_dev)

    return (hip_prog + knee_prog + ankle_prog) / 3.0 * _phase_scale(env, phase_weights)


def reward_stand_height(
    env,
    target_height: float = 0.7043,
    tolerance: float = 0.03,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    phase_weights: tuple[float, ...] = (0.0, 0.0, 0.0, 1.0),
) -> torch.Tensor:
    asset = env.scene[asset_cfg.name]
    pelvis_z = _pelvis_z(asset)
    error = torch.clamp(torch.abs(pelvis_z - target_height) - tolerance, min=0.0)
    return torch.exp(-error * 10.0) * _phase_scale(env, phase_weights)


def penalize_feet_stagger(
    env,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    phase_weights: tuple[float, ...] = (0.0, 0.0, 0.0, 1.0),
) -> torch.Tensor:
    asset = env.scene[asset_cfg.name]
    aid = id(asset)
    if aid not in _foot_ids_cache:
        left_ids, _ = asset.find_bodies(["left_ankle_roll_link"])
        right_ids, _ = asset.find_bodies(["right_ankle_roll_link"])
        _foot_ids_cache[aid] = (left_ids[0], right_ids[0])

    left_id, right_id = _foot_ids_cache[aid]
    x_error = asset.data.body_pos_w[:, left_id, 0] - asset.data.body_pos_w[:, right_id, 0]
    return torch.square(x_error) * _phase_scale(env, phase_weights)


def penalize_symmetry(
    env,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    phase_weights: tuple[float, ...] = (0.0, 0.0, 0.0, 1.0),
) -> torch.Tensor:
    asset = env.scene[asset_cfg.name]
    joint_names = asset.data.joint_names
    joint_pos = asset.data.joint_pos
    name_to_idx = {name: i for i, name in enumerate(joint_names)}

    pairs = [
        ("left_hip_pitch_joint", "right_hip_pitch_joint"),
        ("left_knee_joint", "right_knee_joint"),
        ("left_ankle_pitch_joint", "right_ankle_pitch_joint"),
        ("left_shoulder_pitch_joint", "right_shoulder_pitch_joint"),
        ("left_elbow_joint", "right_elbow_joint"),
    ]

    penalty = torch.zeros(env.num_envs, device=env.device)
    for left_name, right_name in pairs:
        if left_name in name_to_idx and right_name in name_to_idx:
            diff = joint_pos[:, name_to_idx[left_name]] - joint_pos[:, name_to_idx[right_name]]
            penalty += torch.square(diff)

    return penalty * _phase_scale(env, phase_weights)
