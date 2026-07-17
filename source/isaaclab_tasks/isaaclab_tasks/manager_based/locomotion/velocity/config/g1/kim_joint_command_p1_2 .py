"""G1 JointCommand – Phase 1→2 standalone.

Phase 1 최종 관절 자세를 init pose로 사용해 Phase 2만 단독으로 학습하는 환경.
연속 Phase1→2 커리큘럼 없이 Phase 2를 직접 실험하기 위한 파일.
"""

import torch
from isaaclab.managers import CommandTerm
from isaaclab.utils import configclass

from isaaclab_tasks.manager_based.locomotion.velocity.config.g1.joint_command_mdp import (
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
from isaaclab.managers import EventTermCfg as EventTerm
import isaaclab.envs.mdp as mdp

from isaaclab_tasks.manager_based.locomotion.velocity.config.g1.joint_command import (
    G1JointCommandEnvCfg,
    WARMUP_S,
)

# Phase 1 → Phase 2: global phase index offset
_PHASE_START_IDX = 1  # PHASE_TARGETS[1] = Phase 2


# ── 커맨드 클래스 ─────────────────────────────────────────────────────────────

class Phase1To2Command(JointPoseCommand):
    """Phase 1 자세에서 시작해 Phase 2 target만 추종하는 커맨드.

    _update_command를 오버라이드해 항상 PHASE_TARGETS[1](Phase 2)를 참조하고
    COMMAND_PHASE_ID를 2/4=0.5로 고정 → _phase_scale이 phase_weights[1]을 사용.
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

        # global index(=1) 반영: COMMAND_PHASE_ID = (1+1)/4 = 0.5 (Phase 2)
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
class Phase1To2CommandCfg(JointPoseCommandCfg):
    class_type: type[CommandTerm] = Phase1To2Command
    phase_durations: tuple[float, ...] = (10.0,)


@configclass
class G1Phase1To2CommandsCfg:
    base_velocity: None = None  # type: ignore[assignment]
    joint_pose = Phase1To2CommandCfg(
        resampling_time_range=(100000.0, 100000.0),
        warmup_s=WARMUP_S,
    )


# ── 환경 Config ───────────────────────────────────────────────────────────────

@configclass
class G1JointCommandPhase1To2EnvCfg(G1JointCommandEnvCfg):
    """Phase 1 최종 관절 자세를 초기 자세로 사용해 Phase 2만 단독 학습."""

    commands: G1Phase1To2CommandsCfg = G1Phase1To2CommandsCfg()  # type: ignore[assignment]

    def __post_init__(self):
        super().__post_init__()

        # episode 길이: Phase 2 기간 + warmup
        self.episode_length_s = sum(self.commands.joint_pose.phase_durations) + WARMUP_S

        # 훈련 환경과 동일한 눕기 자세로 초기화
        # Isaac Sim 실측 rot은 서 있는 로봇 기준이라 훈련 프레임(눕기)과 다름
        self.scene.robot.init_state.pos = (0.0, 0.0, 0.8)
        self.scene.robot.init_state.rot = (0.866, 0, -0.500, 0)

        self.scene.robot.init_state.joint_pos = {
            ".*_hip_yaw_joint": 0.0,
            ".*_hip_roll_joint": 0.0,
            "left_hip_pitch_joint": -1.3,
            "right_hip_pitch_joint": -1.3,
            "left_knee_joint": 0.1,
            "right_knee_joint": 0.1,
            "waist_.*_joint": 0.0,
            "left_ankle_pitch_joint": -0.05,
            "right_ankle_pitch_joint": -0.05,
            ".*_ankle_roll_joint": 0.0,
            "left_shoulder_pitch_joint": 1.06,
            "right_shoulder_pitch_joint": 1.06,
            "left_shoulder_roll_joint": 0.3,
            "right_shoulder_roll_joint": -0.3,
            ".*_shoulder_yaw_joint": 0.0,
            "left_elbow_joint": 1.57,
            "right_elbow_joint": 1.57,
            ".*_wrist_.*_joint": 0.0,
        }

        self.rewards.action_rate_l2.weight = -0.1
        self.rewards.joint_vel_l2.weight = -1.0e-1 # type: ignore
        self.rewards.dof_acc_l2.weight = -2.0e-4
 
'''
# 부모 값 덮어쓰기
self.rewards.command_leg_deviation.weight = -8.0

# 파라미터 일부만 변경
self.rewards.command_joint_pose.params["sigma"] = 0.2

# phase_weights만 Phase 2 기준으로 튜닝 (index 1이 활성)
self.rewards.command_ankle_pitch_deviation.params["phase_weights"] = (0.0, 8.0, 0.0, 0.0)

# 특정 보상 비활성화
self.rewards.arm_support_penalty = None
'''