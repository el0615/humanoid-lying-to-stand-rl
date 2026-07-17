"""G1 JointCommand – Phase 2→3 standalone.

Phase 2 최종 관절 자세를 init pose로 사용해 Phase 3만 단독으로 학습하는 환경.
"""

import torch
from isaaclab.managers import CommandTerm
from isaaclab.utils import configclass

from isaaclab_tasks.manager_based.locomotion.velocity.config.g1.kim_joint_command_mdp_joint_command_mdp import (
    COMMAND_JOINT_START,
    COMMAND_PHASE_ID,
    COMMAND_PHASE_PROGRESS,
    COMMAND_TARGET_COM_SIGMA,
    COMMAND_TARGET_PELVIS_HEIGHT,
    COMMAND_TARGET_TORSO_HEIGHT,
    COMMAND_TARGET_UPRIGHT,
    PHASE_COUNT,
    PHASE_TARGETS,
    JointPoseCommand,
    JointPoseCommandCfg,
)
from isaaclab_tasks.manager_based.locomotion.velocity.config.g1.kim_joint_command import (
    G1JointCommandEnvCfg,
    WARMUP_S,
)

# Phase 2 → Phase 3: global phase index offset
_PHASE_START_IDX = 2  # PHASE_TARGETS[2] = Phase 3


# ── 커맨드 클래스 ─────────────────────────────────────────────────────────────

class Phase2To3Command(JointPoseCommand):
    """Phase 2 자세에서 시작해 Phase 3 target만 추종하는 커맨드.

    COMMAND_PHASE_ID = 3/4 = 0.75 (Phase 3) 고정
    → _phase_scale이 phase_weights[2]을 사용.
    """

    def _update_command(self):
        elapsed = self._env.episode_length_buf.to(self.device) * self._env.step_dt
        effective_elapsed = (elapsed - self._warmup_s).clamp(min=0.0)
        phase_idx = torch.bucketize(effective_elapsed, self._phase_end_times).clamp(
            max=self._num_phases - 1
        )
        phase_start = self._phase_start_times[phase_idx]
        phase_duration = self._phase_durations[phase_idx]
        phase_progress = torch.clamp(
            (effective_elapsed - phase_start) / phase_duration, min=0.0, max=1.0
        )

        # global index(=2) 반영: COMMAND_PHASE_ID = (2+1)/4 = 0.75 (Phase 3)
        self._command[:, COMMAND_PHASE_ID] = (
            phase_idx.float() + _PHASE_START_IDX + 1.0
        ) / PHASE_COUNT
        self._command[:, COMMAND_PHASE_PROGRESS] = phase_progress

        for i in range(self._num_phases):
            target = PHASE_TARGETS[i + _PHASE_START_IDX]
            mask = phase_idx == i
            if not torch.any(mask):
                continue
            self._command[mask, COMMAND_TARGET_TORSO_HEIGHT] = target["torso_height"]
            self._command[mask, COMMAND_TARGET_PELVIS_HEIGHT] = target["pelvis_height"]
            self._command[mask, COMMAND_TARGET_UPRIGHT] = target["upright"]
            self._command[mask, COMMAND_TARGET_COM_SIGMA] = target["com_sigma"]
            self._command[mask, COMMAND_JOINT_START:] = self._target_table[
                i + _PHASE_START_IDX
            ]


# ── 커맨드 Config ─────────────────────────────────────────────────────────────

@configclass
class Phase2To3CommandCfg(JointPoseCommandCfg):
    class_type: type[CommandTerm] = Phase2To3Command
    phase_durations: tuple[float, ...] = (10.0,)


@configclass
class G1Phase2To3CommandsCfg:
    base_velocity: None = None  # type: ignore[assignment]
    joint_pose = Phase2To3CommandCfg(
        resampling_time_range=(100000.0, 100000.0),
        warmup_s=WARMUP_S,
    )


# ── 환경 Config ───────────────────────────────────────────────────────────────

@configclass
class G1JointCommandPhase2To3EnvCfg(G1JointCommandEnvCfg):
    """Phase 2 최종 관절 자세를 초기 자세로 사용해 Phase 3만 단독 학습."""

    commands: G1Phase2To3CommandsCfg = G1Phase2To3CommandsCfg()  # type: ignore[assignment]

    def __post_init__(self):
        super().__post_init__()

        # episode 길이: Phase 3 기간 + warmup
        self.episode_length_s = sum(self.commands.joint_pose.phase_durations) + WARMUP_S

        # Phase 2 최종 관절값을 초기 자세로 설정
        # rot/pos.z는 Phase 1→2와 동일하게 시작; 실험 후 조정 가능
        self.scene.robot.init_state.pos = (0.0, 0.0, 0.8)
        self.scene.robot.init_state.rot = (0.866, 0.0, -0.500, 0.0)
        self.scene.robot.init_state.joint_pos = {
            ".*_hip_yaw_joint": 0.0,
            ".*_hip_roll_joint": 0.0,
            "left_hip_pitch_joint": -2.4,
            "right_hip_pitch_joint": -2.4,
            "left_knee_joint": 2.8,
            "right_knee_joint": 2.8,
            "waist_.*_joint": 0.0,
            "left_ankle_pitch_joint": -0.7,
            "right_ankle_pitch_joint": -0.7,
            ".*_ankle_roll_joint": 0.0,
            "left_shoulder_pitch_joint": 1.09,
            "right_shoulder_pitch_joint": 1.09,
            "left_shoulder_roll_joint": 0.3,
            "right_shoulder_roll_joint": -0.3,
            ".*_shoulder_yaw_joint": 0.0,
            "left_elbow_joint": 1.57,
            "right_elbow_joint": 1.57,
            ".*_wrist_.*_joint": 0.0,
        }
