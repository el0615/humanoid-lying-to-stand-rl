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
        "torso_height": 0.354,
        "pelvis_height": 0.072,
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

        "torso_height": 0.343,
        "pelvis_height": 0.073,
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
    # torso COM z=0.4060, pelvis COM z=0.1486  (Isaac Sim 실측)
    {
        "torso_height": 0.384,
        "pelvis_height": 0.126,
        "upright": 0.75,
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
            "left_shoulder_roll_joint":   0.6,
            "right_shoulder_roll_joint":  -0.6,
            "left_elbow_joint":        1.57,
            "right_elbow_joint":       1.57,
        },
    },
    # ── Phase 4: 기립 ────────────────────────────────────────────────────────
    # torso COM z=1.0076, pelvis COM z=0.7043  (Isaac Sim 실측)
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

# Robot init_state joint positions (lying-down pose at episode start).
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

# Per-phase start joint positions for linear interpolation.
# Phase 0 starts from init_state; Phase N starts from Phase N-1 end target.
_START_TABLE = torch.tensor(
    [
        [_INIT_JOINT_POS.get(name, 0.0) for name in COMMAND_JOINT_NAMES],
    ] + [
        [PHASE_TARGETS[i]["joints"].get(name, 0.0) for name in COMMAND_JOINT_NAMES]
        for i in range(PHASE_COUNT - 1)
    ],
    dtype=torch.float32,
)

# Per-phase start scalar targets for linear interpolation.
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
        # arm joints start index in COMMAND_JOINT_NAMES (shoulder~wrist)
        self._arm_joint_start = next(
            i for i, n in enumerate(COMMAND_JOINT_NAMES) if "shoulder" in n
        )
        # phases where arm joints jump immediately to target (no interp)
        self._arm_instant_phases: set[int] = set(getattr(cfg, "arm_instant_phases", []))
        self._phase_end_times = torch.cumsum(self._phase_durations, dim=0)
        self._phase_start_times = torch.cat([torch.zeros(1, device=self.device), self._phase_end_times[:-1]])
        for i in range(PHASE_COUNT):
            # self.metrics[f"torso_height_phase{i+1}"] = torch.zeros(self.num_envs, device=self.device)
            # self.metrics[f"torso_error_phase{i+1}"] = torch.zeros(self.num_envs, device=self.device)
            self.metrics[f"torso_height_hold_phase{i+1}"] = torch.zeros(self.num_envs, device=self.device)
            self.metrics[f"torso_error_hold_phase{i+1}"] = torch.zeros(self.num_envs, device=self.device)
            # self.metrics[f"pelvis_height_phase{i+1}"] = torch.zeros(self.num_envs, device=self.device)
            self.metrics[f"pelvis_height_hold_phase{i+1}"] = torch.zeros(self.num_envs, device=self.device)
            # self.metrics[f"joint_mae_phase{i+1}"] = torch.zeros(self.num_envs, device=self.device)
            self.metrics[f"joint_mae_hold_phase{i+1}"] = torch.zeros(self.num_envs, device=self.device)
        # 에피소드 내 running mean 계산용 step count [PHASE_COUNT, num_envs]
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
            # n = self._phase_step_count[i][mask]
            # if self._torso_body_idx is not None:
            #     torso_z = asset.data.body_com_pos_w[mask, self._torso_body_idx, 2]
            #     m = self.metrics[f"torso_height_phase{i+1}"][mask]
            #     self.metrics[f"torso_height_phase{i+1}"][mask] = m + (torso_z - m) / n
            #     m = self.metrics[f"torso_error_phase{i+1}"][mask]
            #     self.metrics[f"torso_error_phase{i+1}"][mask] = m + (torso_z - PHASE_TARGETS[i]["torso_height"] - m) / n
            # if self._pelvis_body_idx is not None:
            #     pelvis_z = asset.data.body_com_pos_w[mask, self._pelvis_body_idx, 2]
            #     m = self.metrics[f"pelvis_height_phase{i+1}"][mask]
            #     self.metrics[f"pelvis_height_phase{i+1}"][mask] = m + (pelvis_z - m) / n
            if self._joint_ids_cache:
                target = self._target_table[i].unsqueeze(0)

                # hold 구간 (interp_progress == 1.0) 전용 메트릭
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
        # 에피소드 종료 시 count 초기화 (metrics는 베이스 클래스 reset()이 0으로 초기화)
        self._phase_step_count[:, env_ids] = 0
        self._hold_step_count[:, env_ids] = 0
        self._update_command()

    def _update_command(self):
        elapsed = self._env.episode_length_buf.to(self.device) * self._env.step_dt
        # warmup_s 동안은 페이즈 타이머를 진행하지 않음
        effective_elapsed = (elapsed - self._warmup_s).clamp(min=0.0)
        phase_idx = torch.bucketize(effective_elapsed, self._phase_end_times).clamp(max=self._num_phases - 1)
        phase_start = self._phase_start_times[phase_idx]
        # interp_progress: 0→1 in interp_s seconds, then held at 1.0 for remaining hold time
        interp_s = self._interp_s_table[phase_idx]
        interp_progress = torch.clamp((effective_elapsed - phase_start) / interp_s, min=0.0, max=1.0)
        # cosine smoothing: C1 연속 (시작/끝에서 속도=0)
        interp_smooth = 0.5 * (1.0 - torch.cos(torch.pi * interp_progress))

        # Phase ID는 항상 PHASE_COUNT=4 기준으로 정규화 (커리큘럼 resume 시 일관성 유지)
        self._command[:, COMMAND_PHASE_ID] = (phase_idx.float() + 1.0) / PHASE_COUNT
        self._command[:, COMMAND_PHASE_PROGRESS] = interp_progress
        for i, target in enumerate(PHASE_TARGETS[:self._num_phases]):
            mask = phase_idx == i
            if not torch.any(mask):
                continue
            t_s = interp_smooth[mask]                # [n] cosine-smoothed
            t   = t_s.unsqueeze(-1)                  # [n, 1]
            s = PHASE_SCALAR_STARTS[i]
            self._command[mask, COMMAND_TARGET_TORSO_HEIGHT] = s["torso_height"] + t_s * (target["torso_height"] - s["torso_height"])
            self._command[mask, COMMAND_TARGET_PELVIS_HEIGHT] = s["pelvis_height"] + t_s * (target["pelvis_height"] - s["pelvis_height"])
            self._command[mask, COMMAND_TARGET_UPRIGHT]       = s["upright"]       + t_s * (target["upright"]       - s["upright"])
            self._command[mask, COMMAND_TARGET_COM_SIGMA]     = s["com_sigma"]     + t_s * (target["com_sigma"]     - s["com_sigma"])
            joint_targets = self._start_table[i] + t * (self._target_table[i] - self._start_table[i])
            # arm instant: Phase 4에서 팔 관절은 즉시 target으로
            if i in self._arm_instant_phases:
                arm_s = self._arm_joint_start
                joint_targets[:, arm_s:] = self._target_table[i, arm_s:].unsqueeze(0)
            self._command[mask, COMMAND_JOINT_START:] = joint_targets


@configclass
class JointPoseCommandCfg(CommandTermCfg):
    class_type: type[CommandTerm] = JointPoseCommand
    phase_durations: tuple[float, ...] = PHASE_DURATIONS
    warmup_s: float = 2.0   # 에피소드 시작 후 이 시간(초) 동안 보상·페이즈 타이머 정지
    interp_s: float | tuple[float, ...] = 3.0   # 페이즈별 보간 시간 (float → 전체 동일, tuple → 페이즈별 지정)
    arm_instant_phases: tuple[int, ...] = ()  # 팔 관절을 즉시 target으로 설정할 phase index 목록


_joint_ids_cache: dict[int, list[int]] = {}
_torso_id_cache: dict[int, int | None] = {}
_pelvis_id_cache: dict[int, int] = {}
_foot_ids_cache: dict[int, tuple[int, int]] = {}
_support_body_ids_cache: dict[int, list[int]] = {}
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
    phase4_interp_scale: bool = False,
):
    asset = env.scene[asset_cfg.name]
    indices = _joint_ids(asset)
    if not indices:
        return torch.zeros(env.num_envs, device=env.device)
    target = _command_joint_targets(env, asset, indices)
    mse = torch.mean(torch.square(asset.data.joint_pos[:, indices] - target), dim=-1)
    reward = torch.exp(-mse / (sigma ** 2)) * _phase_scale(env, phase_weights)
    if phase4_interp_scale:
        command = env.command_manager.get_command("joint_pose")
        phase_id = (command[:, COMMAND_PHASE_ID] * PHASE_COUNT).round().long().clamp(0, PHASE_COUNT - 1)
        interp_progress = command[:, COMMAND_PHASE_PROGRESS]
        phase4_mask = phase_id == (PHASE_COUNT - 1)
        reward[phase4_mask] = reward[phase4_mask] * interp_progress[phase4_mask]
    return reward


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


_feet_vel_ids_cache: dict[int, tuple[int, int]] = {}


def penalize_feet_xy_vel(
    env,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    phase_weights: tuple[float, ...] = (0.0, 0.0, 0.0, 1.0),
) -> torch.Tensor:
    """발(ankle roll link)의 수평(xy) 속도 패널티 - 발 미끄러짐 방지."""
    asset = env.scene[asset_cfg.name]
    aid = id(asset)
    if aid not in _feet_vel_ids_cache:
        left_ids, _  = asset.find_bodies(["left_ankle_roll_link"])
        right_ids, _ = asset.find_bodies(["right_ankle_roll_link"])
        _feet_vel_ids_cache[aid] = (left_ids[0], right_ids[0])
    l_id, r_id = _feet_vel_ids_cache[aid]
    left_vel  = asset.data.body_lin_vel_w[:, l_id, :2]   # [N, 2]
    right_vel = asset.data.body_lin_vel_w[:, r_id, :2]   # [N, 2]
    penalty = torch.sum(torch.square(left_vel), dim=-1) + torch.sum(torch.square(right_vel), dim=-1)
    return penalty * _phase_scale(env, phase_weights)


def penalize_low_torso_height(
    env,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    phase_weights: tuple[float, ...] = (0.0, 0.0, 0.0, 1.0),
):
    """목표 높이보다 낮을 때 선형 패널티 (Phase 4 전용)."""
    asset = env.scene[asset_cfg.name]
    command = env.command_manager.get_command("joint_pose")
    deficit = torch.clamp(command[:, COMMAND_TARGET_TORSO_HEIGHT] - _torso_z(asset), min=0.0)
    return deficit * _phase_scale(env, phase_weights)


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
