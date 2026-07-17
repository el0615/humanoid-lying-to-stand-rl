"""
G1 Standup Training Environment v2
=====================================
팀원 영향 없이 독립적으로 동작하는 기립 학습 환경.
velocity_env_cfg.py를 직접 수정하지 않고, __post_init__에서 덮어씀.

velocity_env_cfg.py 기반 수정 내용:
  1. Terrain → flat plane (rough terrain 제거)
  2. Curriculum → 비활성화
  3. Height scanner → 비활성화 (평지에서 불필요)
  4. 관절 마찰 랜덤화 → 기립 핵심 관절(hip_pitch, knee)은 낮게 유지
     (shoulder_roll, hip_yaw 등 고정 관절만 높은 마찰 적용)
  5. 관절 리셋 → 누운 자세 기준으로 약간의 노이즈만 추가
  6. Velocity command → 기립 학습에 불필요하므로 zero로 고정
"""

import torch
from isaaclab.managers import EventTermCfg as EventTerm, SceneEntityCfg
from isaaclab.managers import TerminationTermCfg as TermTerm
from isaaclab.utils import configclass
import isaaclab.envs.mdp as mdp
import isaaclab.sim as sim_utils
from isaaclab.terrains import TerrainImporterCfg

from isaaclab_tasks.manager_based.locomotion.velocity.config.g1.flat_env_cfg_isolated import (
    G1HostStandupEnvCfg,
    G1HostStandupEnvCfg_PLAY,
    # get_current_phase,
    # apply_phase_adaptive_host_assist,
    # fix_rotation_joints,
    # phase_based_termination,
)


# ─────────────────────────────────────────────────────────
# 기립 핵심 관절 전용 마찰 랜덤화 함수
# velocity_env_cfg.py의 randomize_joint_parameters 대체
# ─────────────────────────────────────────────────────────

def randomize_joint_param_standup(env, env_ids):
    """
    기립 학습용 관절 파라미터 랜덤화.

    velocity_env_cfg 기본값은 모든 관절에 동일한 마찰(최대 1.0)을 추가.
    기립 핵심 관절(hip_pitch, knee)에 마찰이 과다하면 기립 동작이 억제됨.

    수정:
      - 고정 관절(hip_yaw, shoulder_roll/yaw, elbow_roll, ankle): 높은 마찰 유지
      - 기립 핵심 관절(hip_pitch, hip_roll, knee, elbow_pitch, shoulder_pitch): 낮은 마찰
    """
    asset = env.scene["robot"]
    joint_names = asset.joint_names

    # ── 기립 핵심 관절 ──────────────────────────────
    standup_patterns = ['hip_pitch', 'hip_roll', 'knee', 'elbow_pitch', 'shoulder_pitch', 'torso']
    standup_idx = [i for i, n in enumerate(joint_names)
                   if any(p in n for p in standup_patterns)]

    # ── 고정/보조 관절 ─────────────────────────────
    fixed_patterns = ['hip_yaw', 'shoulder_roll', 'shoulder_yaw', 'elbow_roll',
                      'ankle_pitch', 'ankle_roll', 'wrist', 'palm', 'one_joint',
                      'two_joint', 'three_joint', 'four_joint', 'five_joint',
                      'six_joint', 'zero_joint']
    fixed_idx = [i for i, n in enumerate(joint_names)
                 if any(p in n for p in fixed_patterns)]

    if len(standup_idx) == 0 and len(fixed_idx) == 0:
        return

    n = len(env_ids)
    device = env.device

    # 기립 핵심 관절: 마찰 낮게 (0.001 ~ 0.05 추가)
    if len(standup_idx) > 0:
        standup_t = torch.tensor(standup_idx, dtype=torch.long, device=device)
        current_f = asset.data.default_joint_friction_coeff.clone()
        delta_f = torch.rand(n, len(standup_idx), device=device) * 0.05 + 0.001
        current_f[env_ids[:, None], standup_t.unsqueeze(0)] += delta_f
        asset.write_joint_friction_coefficient_to_sim(
            current_f[env_ids[:, None], standup_t],
            joint_ids=standup_t, env_ids=env_ids
        )

        current_a = asset.data.default_joint_armature.clone()
        delta_a = torch.rand(n, len(standup_idx), device=device) * 0.01 + 0.001
        current_a[env_ids[:, None], standup_t.unsqueeze(0)] += delta_a
        asset.write_joint_armature_to_sim(
            current_a[env_ids[:, None], standup_t],
            joint_ids=standup_t, env_ids=env_ids
        )

    # 고정/보조 관절: 마찰 높게 (0.1 ~ 0.8 추가)
    if len(fixed_idx) > 0:
        fixed_t = torch.tensor(fixed_idx, dtype=torch.long, device=device)
        current_f2 = asset.data.default_joint_friction_coeff.clone()
        delta_f2 = torch.rand(n, len(fixed_idx), device=device) * 0.7 + 0.1
        current_f2[env_ids[:, None], fixed_t.unsqueeze(0)] += delta_f2
        asset.write_joint_friction_coefficient_to_sim(
            current_f2[env_ids[:, None], fixed_t],
            joint_ids=fixed_t, env_ids=env_ids
        )


# ─────────────────────────────────────────────────────────
# 메인 환경 설정
# ─────────────────────────────────────────────────────────

@configclass
class G1StandupV2EnvCfg(G1HostStandupEnvCfg):
    """
    기립 학습 환경 v2.
    팀원 영향 없이 독립 동작. velocity_env_cfg.py 미수정.
    """

    def __post_init__(self):
        # 부모 __post_init__ 먼저 호출 (G1HostStandupEnvCfg)
        super().__post_init__()

        # ── 1. Terrain → flat plane ─────────────────────
        # velocity_env_cfg.py 기본값: rough terrain (curriculum)
        # 기립 학습: 평평한 지면이 필요
        self.scene.terrain = TerrainImporterCfg(
            prim_path="/World/ground",
            terrain_type="plane",
            collision_group=-1,
            physics_material=sim_utils.RigidBodyMaterialCfg(
                friction_combine_mode="multiply",
                restitution_combine_mode="multiply",
                static_friction=1.0,
                dynamic_friction=1.0,
            ),
            debug_vis=False,
        )

        # ── 2. Curriculum → 비활성화 ────────────────────
        # rough terrain curriculum은 기립 학습에 불필요
        self.curriculum.terrain_levels = None

        # ── 3. Height scanner → 비활성화 ───────────────
        # 평지에서 height scan은 항상 동일 → 관측에서 제거
        self.scene.height_scanner = None
        self.observations.policy.height_scan = None

        # ── 4. Velocity command → zero ─────────────────
        # 기립 학습에서 velocity command는 무의미한 노이즈
        # (속도 0 명령으로 고정)
        self.commands.base_velocity.ranges.lin_vel_x = (0.0, 0.0)
        self.commands.base_velocity.ranges.lin_vel_y = (0.0, 0.0)
        self.commands.base_velocity.ranges.ang_vel_z = (0.0, 0.0)

        # ── 5. 관절 마찰 랜덤화 교체 ───────────────────
        # velocity_env_cfg 기반 randomize_joint_param을
        # 기립 전용 함수로 교체 (핵심 관절 마찰 억제)
        self.events.randomize_joint_param = EventTerm(
            func=randomize_joint_param_standup,
            mode="reset",
            min_step_count_between_reset=720,
        )

        # ── 6. 에피소드 길이 조정 ───────────────────────
        # rough 기본값(20s)보다 길게: 기립 과정이 오래 걸림
        self.episode_length_s = 30.0


@configclass
class G1StandupV2EnvCfg_PLAY(G1StandupV2EnvCfg):
    def __post_init__(self):
        super().__post_init__()
        self.episode_length_s = 40.0
        self.scene.num_envs = 50
        self.observations.policy.enable_corruption = False
        self.events.base_external_force_torque = None
