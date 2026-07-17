"""
G1 Supine-to-Stand — Natural Get-Up (v39)
=========================================
등을 댄 누운 자세에서 자연스러운 기립 동작 학습.

v40: HoST 수직력 구조 수정 — 공중부양 완전 차단
- Phase 1 수직력: 0.4 → 0.0 (누운 상태 절대 HoST 수직 부양 금지)
- Phase 2 수직력: feet_contact 조건부 + 최소화 (0.20~0.40 → 발 지면 접촉 시만)
- Phase 1 shoulder_pitch 목표: +1.40 → +0.30 (점진적 팔 회전, 급격한 반동력 방지)
- shoulder_pitch 액추에이터 stiffness: 100 → 70 (팔 회전 속도 완화)
- 원인: 손이 뒤에서 지면을 짚는 순간 torso HoST=지렛대 힘점 / 손=받침점 → 하체 공중 부양

v39: Phase 3-4 동작 수정 — 4-point stance 이후 스쿼트 전환
- H_SITUP: 0.46 → 0.40 (4-point stance 골반 높이가 낮아도 Phase 3 트리거 가능)
- PHASE_TARGETS[3]: 더 깊은 스쿼트 진입 (hip -1.00, knee 1.40, ankle -0.25, elbow 0.10)
- PHASE_TARGETS[4]: 안정적인 스쿼트 자세 (hip -0.80, knee 1.20, ankle -0.30)
- penalty_palm_off_ground: Phase 3에서 sp < +0.30이면 해제 (팔 앞으로 스윙 시 손이 자연히 떠도 됨)
- reward_palm_ground_contact: Phase 3에서 sp > 0.00일 때만 (손가락 끌기 보상)
- reward_arm_push Phase 3: elbow 신전 + shoulder_pitch→0 동시 보상 (팔 스윙 강화)

v38: CRITICAL — shoulder_pitch 부호 전체 수정 (3개월 버그 수정)
- G1에서 양(+)의 shoulder_pitch = 팔 뒤로, 음(-)의 shoulder_pitch = 팔 앞으로 (반대로 알고 있었음)
- test_shoulder_backward.py 실험으로 확인: action=-2.80(sp=-1.40) → 팔이 앞으로 → 앞으로 쓰러짐
- PHASE_TARGETS[1/2] shoulder_pitch: -1.40 → +1.40 (올바른 뒤로 방향)
- SP_GATE_PHASE3: -1.30 → +1.30 (Phase2→3 조건: sp > +1.30 달성해야 전환)
- reward_arm_push Phase 2 target: -1.40 → +1.40
- reward_shoulder_progress_phase2: -sp/1.40 → sp/1.40 (sp=+1.40일 때 r=1.0)
- penalty_arm_not_used: sp+0.90>0 → 0.90-sp>0 (sp<+0.90이면 패널티)
- penalty_shoulder_pitch_forward: 음수 방향 패널티 → 양수 방향 부재 패널티로 전환
- penalty_arm_forward_phase2: sp+1.10>0 → 1.10-sp>0 (sp<+1.10이면 패널티)
- HoST Phase2 조건부: sp<-1.00 → sp>+1.00
- penalty_arm_backward_late: clamp(-sp) → clamp(sp) (Phase4-5에서 sp>0 = 뒤에 남은 팔)

v37: Phase 1부터 어깨 뒤로 회전 강제 — HoST 착취 구조적 차단
- PHASE_TARGETS[1] shoulder_pitch: -0.60 → -1.40 (Phase 1=Phase 2 동일 목표, 처음부터 강제)
- reward_shoulder_progress_phase2: Phase 2 only → Phase 1+2 (처음부터 선형 gradient 제공)
- penalty_arm_not_used: Phase 2 only → Phase 1+2 (처음부터 sp<-0.90 강제)
- penalty_shoulder_pitch_forward Phase1 임계값: -0.30 → -0.80 (목표 -1.40에 더 빠르게 강제)
- 물리적 한계 없음: shoulder_pitch URDF 범위 -3.09 rad, 목표 -1.40 여유롭게 달성 가능

v36: 팔꿈치 완전 고정 + Phase 2 조건부 HoST (팔 뒤로 돌아야 상체 세워짐)
- Phase 2 HoST 조건부: sp < -1.00 달성 전 40%, 달성 후 80% (팔 없이 혼자 못 일어남)
- penalty_elbow_pitch_phase12 신규: Phase 1-2 팔꿈치를 목표값(0.20/0.15)에 고정, weight=-400
- elbow_roll_pen weight: -400 → -800 (팔뚝 전완 회전 완전 차단)
- elbow_hyperext_pen weight: -500 → -800 (전 Phase 팔꿈치 역방향 꺾임 차단)

v35: 팔꿈치 역방향 꺾임 완전 차단 + Phase 1 어깨 선회전 강제
- penalty_elbow_hyperextension: Phase 2-3 → 전 Phase (Phase 1 포함) 확대 적용
- PHASE_TARGETS[1] shoulder_pitch: -0.10 → -0.60 (Phase 2 목표 -1.40까지 탐색 거리 단축)
- penalty_shoulder_pitch_forward: Phase 1에서 sp > -0.30 패널티 추가 (Phase 2는 기존 sp > 0 유지)
- 현재 진행 중인 v34 학습은 구 코드로 동작 → 반드시 재시작 필요

v34: std collapse 방지 + shoulder_roll 보상 충돌 수정
- entropy_coef: 0.005 → 0.01 (rsl_rl_ppo_cfg.py: slow entropy collapse 방지)
- flat_feet weight: 100.0 → 50.0 (gradient 폭발 방지)
- ankle_pitch_pos_pen weight: -500.0 → -200.0 (gradient 폭발 방지)
- penalty_arm_raise_phase2 임계값: 0.70 → 1.00 (Phase2 shoulder_roll 목표 0.80과 직접 충돌 수정)
- penalty_arm_elevation MAX_ROLL: 0.70 → 0.90 (Phase2 목표 0.80 허용)
- arm_not_used_pen weight: -600.0 → -300.0 (Phase2 초기 물리적 제약 구간에서 gradient 폭발 방지)
- 처음부터 새로 학습 (run_name: g1_standup_v34)

v33: Phase 2 HoST 0.80 복원 + 팔 직선화 + SP_GATE 강화 + ankle 패널티 + 처음부터 학습
- Phase 2 HoST: 0.40 → 0.80 (핵심 — v6에서 팔 회전 성공 원인. 40%는 Phase 2 생존 자체에 급급)
- Phase 2 elbow_pitch: 0.60 → 0.15 (팔 직선 채 어깨만으로 회전 — v6 방식, 협응 단순화)
- Phase 2 shoulder_roll: 0.55 → 0.80 (T자 넓게 — backward rotation 자연 유도, v6 방식)
- Phase 3 HoST: 0.80 → 0.55 (팔 없이 HoST로 상체 세우는 문제 방지)
- SP_GATE_PHASE3: -1.00 → -1.30 (Phase 2→3 전환 어깨 회전 요구량 강화)
- PHASE_TARGETS[3] shoulder_pitch: -0.40 → 0.00 (Phase 3에서 팔 앞으로 복귀)
- flat_feet weight: 30.0 → 100.0 (발바닥 전체 밀착 최대 강화)
- penalty_ankle_pitch_positive 신규: Phase 1-4 ankle_pitch>0 → weight=-500
- dof_pos_limits.weight: -1.0 → 0.0 (관절 한계 패널티 제거 — limit 차단 해소)
- 처음부터 새로 학습 (v31 체크포인트 어깨 회전 실패 정책 계승 차단)

v31: Phase 2 HoST 복원 + shoulder_pitch 앞방향 강력 차단 + 팔꿈치 과굽힘 차단
- Phase 2 HoST: 5% → 40% (핵심 수정 — 5%이면 Phase 2가 아예 활성화 안 돼서 팔 학습 불가)
- penalty_shoulder_pitch_forward 신규: Phase 1-2에서 sp>0 (팔이 앞/위로) → weight=-800
- penalty_elbow_overbend 신규: Phase 2에서 ep>1.0 (팔꿈치 과굽힘) → weight=-300

v30: elbow_roll(전완 비틀기) 강력 차단 + _get_hand_ids 패턴 수정
- penalty_elbow_roll 신규: Phase 1-4에서 |elbow_roll| > 0.05 → weight=-400
- _get_hand_ids: ".*rubber_hand" 패턴 추가 (G1 29DOF body명 = left/right_wrist_roll_rubber_hand)
- elbow_roll actuator stiffness 80→120, damping 8→20
- penalty_asymmetry: elbow_roll 비대칭 패널티 추가

v29: Phase 전환 "연속 유지" 방식 + Phase 2 HoST 수직력 최소화 + 팔/다리 이격
- Phase 전환 조건을 PHASE_HOLD_STEPS(40) 스텝 연속 만족 시에만 허용 (순간 통과 완전 차단)
  — env._sphase / env._sphase_counter 상태 보존, _update_sustained_phase() 매 스텝 호출
- Phase 2 HoST 수직력: 0.30 → 0.05 (팔이 상체를 직접 세워야 함, HoST는 최소 안정화 보조만)
- PHASE_TARGETS[2] shoulder_roll: 0.40 → 0.55 (팔-몸통/다리 이격으로 엉킴 방지)
- penalty_arm_raise_phase2 임계값: 0.50 → 0.70 (shoulder_roll 0.55 목표 허용)
- penalty_arm_elevation MAX_ROLL: 0.55 → 0.70
- penalty_feet_distance: Phase 3+ → Phase 1+ (누운 상태부터 다리 간격 제어)
- 신규 penalty_hip_roll_spread: Phase 1-2 hip_roll 과도 벌어짐 패널티

v28: Phase 전환 조건 이중 gating 강화 + 팔꿈치 과신전 패널티
- Phase2→3: sp_mean < -1.00(rad) AND palm_z < 0.05m (if detectable)
- Phase3→4: gz_b < -0.65 (상체가 수직에 가까워야 전환) — elbow gating 버그 완전 제거
- PHASE_TARGETS[2] shoulder_pitch -0.95 → -1.40 (손바닥 지면 접촉 위해 더 뒤로)
- reward_arm_push Phase 2 target -0.95 → -1.40
- reward_shoulder_progress_phase2 분모 /0.95 → /1.40
- penalty_arm_not_used 임계값 -0.60 → -0.90
- penalty_arm_forward_phase2 임계값 -0.80 → -1.10
- 신규 penalty_elbow_hyperextension: Phase 2-3 ep_pitch < 0.05 → weight=-500

v27: Phase 전환 조건 개선 + HoST 역할 교정 + 발바닥 강제 접지
- Phase2→3: arm-angle gating → 손바닥 실제 지면 접촉 gating (palm_z < 0.06m)
- Phase3→4: 신규 elbow 신전 gating 추가 (ep_mean < 0.35rad)
- Phase 2 HoST 수직력 1.0 → 0.30 (팔/손바닥이 상체 세워야 함, HoST가 대신하지 않음)
- penalty_feet_off_ground: Phase 2 완화(0.3×) 제거, 전 Phase 동일 강도, weight -250→-500
- reward_flat_feet: Phase 3-4 → Phase 2-5로 확장
- reward_feet_contact: weight 20→35

v26: Phase2→3 전환 arm-angle gating + 손바닥 지면 밀착 보상/패널티
- get_phase에 sp_mean 파라미터 추가: shoulder_pitch < -0.70(≈40°) 달성 전 Phase3 차단
- _phase(env) 헬퍼: 모든 보상/패널티 함수가 gated phase 사용 (termination은 ungated 유지)
- _get_hand_ids(env): 손바닥 body 캐시 (palm_link → hand_link → wrist_link → elbow_roll_link 순)
- 신규 reward_palm_ground_contact: Phase2-4 손바닥 z<0.04m → weight=+80
- 신규 penalty_palm_off_ground: Phase2-4 손바닥 z>0.08m → weight=-350
- apply_getup_assist도 gated phase 사용 (HoST 힘도 올바른 Phase에 적용)

v25: Phase 2 shoulder_pitch 뒤로 회전 강화 — 손 지면 접촉 및 상체 기립 유도
- penalty_arm_forward_phase2 임계값 -0.60 → -0.80 (46° 이상 돌려야 패널티 소멸)
- penalty_arm_not_used 임계값 -0.30 → -0.60 (sp=-0.40 달성해도 여전히 패널티)
- reward_arm_push Phase 2 sharpness 3.0 → 6.0 (목표 -0.95 근방 강한 피크)
- reward_arm_push weight 60 → 100
- 신규: reward_shoulder_progress_phase2 (선형 보상 weight=+50, 목표에서 멀어도 기울기 유지)

v24: Phase 2 팔 동작 교정 — shoulder_roll(옆으로) 완전 차단, shoulder_pitch(뒤로)만 장려
- PHASE_TARGETS[2] shoulder_roll 0.80 → 0.40 (T자 포즈 목표 제거)
- penalty_arm_elevation MAX_ROLL 0.90 → 0.55 (팔이 어깨 높이 이상 올라가는 것 차단)
- reward_arm_push Phase 2: shoulder_roll 성분 완전 제거, shoulder_pitch=-0.95만 보상
- 신규: penalty_arm_raise_phase2 (Phase 2 shoulder_roll > 0.50 → weight=-500 강력 패널티)

v23: v12 기반으로 완전 복원 + Phase 5 기립 강화 + 양반다리 방지
- v12 HoST 완전 복원 (0.4*p1 + 1.0*p23 + 1.1*p4)
- v12 get_assist_strength 완전 복원 (Phase1=0.80)
- v12 penalty_roll Phase1 스케일 복원 (0.05)
- v12 hip_yaw_penalty 복원 (-40.0)
- v12 dof_torques_l2 복원 (-5.0e-5)
- v12 pitch 토크 phase-gating 적용 (Phase 1-2는 pitch 없음, Phase 3+만)
- v12 H_TARGET=0.76, Phase5 G1 MIMIC 목표 복원
- 추가: arm_push 보상 (Phase 2 팔 뒤로 + Phase 3 팔꿈치 반동)
- 추가: 양반다리 방지 패널티 (foot_direction, feet_distance, hip_yaw_extreme) — 합리적 강도

목표 동작 흐름:
1 SUPINE  : 무릎/고관절 굽히기, 팔은 초기 근처 유지 (몸체 회전 방지)
2 SITUP   : 굽혀진 팔을 어깨로 45~70° 뒤로 회전 → 상체 세우기
3 CROUCH  : 팔꿈치 피며 반동 → 엉덩이 들어올림
4 RISING  : 낮은 스쿼트 자세
5 STAND   : 무릎/고관절 펴며 G1 MIMIC 직립
"""

import torch
import isaaclab.sim as sim_utils
from isaaclab.utils import configclass
from isaaclab.managers import (
    SceneEntityCfg,
    EventTermCfg as EventTerm,
    RewardTermCfg as RewTerm,
    TerminationTermCfg as TermTerm,
)
from isaaclab.sensors import ContactSensorCfg
from isaaclab_tasks.manager_based.locomotion.velocity.config.g1.rough_env_cfg import G1RoughEnvCfg, G1Rewards
from isaaclab_tasks.manager_based.locomotion.velocity.config.g1 import g1_standup_env_cfg
from isaaclab.managers import CurriculumTermCfg as CurrTerm

H_SUPINE = 0.26  # v42: 0.32→0.26 — shoulder_roll=0으로 팔 기하학 개선되면 더 낮아도 Phase3 진입
H_SITUP  = 0.38
H_CROUCH = 0.55
H_RISING = 0.65
H_TARGET = 0.76  # G1 MIMIC 기립 높이


SP_GATE_PHASE3    = +1.10  # v42: 1.20→1.10 완화 — 팔 직선 기하학으로 더 쉽게 손 지면 접촉
PALM_GATE_PHASE3  =  0.18  # v42: 0.15→0.18 완화 — 완전 직선 팔 손바닥 높이 허용
EP_GATE_PHASE4    =  0.15  # v42: Phase3→4: elbow_pitch < 0.15 (팔꿈치 충분히 펴짐)
TORSO_GATE_PHASE4 = -0.65  # Phase4→5: projected_gravity_b_z < -0.65 (상체 ~50° 수직)
PHASE_HOLD_STEPS  =  20    # v42: 40→20 스텝 연속 — Phase 전환 더 쉽게
_HAND_BODY_CACHE: dict = {}


def get_phase(height: torch.Tensor,
              palm_z: torch.Tensor | None = None,
              sp_mean: torch.Tensor | None = None,
              gz_b: torch.Tensor | None = None) -> torch.Tensor:
    """골반 높이 기반 Phase 결정 (1~5).

    Phase2→3 이중 gating:
      sp_mean > SP_GATE_PHASE3(+1.20): 어깨를 뒤로 충분히 돌려야 전환 (양수=뒤로)
      palm_z < PALM_GATE_PHASE3(0.15): 손바닥이 지면 근처에 있어야 전환 (v40: 완화)
      height 조건 제거: 팔+손 조건만으로 4-point stance 판단 (height는 상위 Phase에서 검증)
    Phase3→4 torso gating:
      gz_b < TORSO_GATE_PHASE4(-0.65): 상체가 충분히 수직이어야 전환
    """
    p = torch.ones_like(height, dtype=torch.long)
    p[height >= H_SUPINE] = 2

    # v40: sp+palm 조건으로 Phase 3 판단 (height 조건은 H_SUPINE만 유지)
    # 주의: sp_mean/palm_z 없이 호출 시(termination 등) height만으로 판단
    phase3_cond = (height >= H_SUPINE)  # 최소: 누운 상태 아님
    if sp_mean is not None:
        phase3_cond = phase3_cond & (sp_mean > SP_GATE_PHASE3)
    if palm_z is not None:
        phase3_cond = phase3_cond & (palm_z < PALM_GATE_PHASE3)
    p[phase3_cond] = 3

    phase4_cond = height >= H_CROUCH
    if gz_b is not None:
        phase4_cond = phase4_cond & (gz_b < TORSO_GATE_PHASE4)
    p[phase4_cond] = 4

    p[height >= H_RISING] = 5
    return p


def _update_sustained_phase(env) -> None:
    """매 스텝 호출: PHASE_HOLD_STEPS 연속 조건 만족 시에만 Phase 상승 허용.

    env._sphase        : 각 env의 현재 committed phase (1~5)
    env._sphase_counter: 현재 phase 업그레이드 조건을 연속으로 만족한 스텝 수
    리셋 시 height < H_SUPINE → Phase 1 자동 복귀.
    """
    if not hasattr(env, '_sphase'):
        # Phase 0부터 시작 — 고관절/무릎 완전히 일자인 상태
        env._sphase         = torch.zeros(env.num_envs, dtype=torch.long, device=env.device)
        env._sphase_counter = torch.zeros(env.num_envs, dtype=torch.long, device=env.device)

    asset  = env.scene["robot"]
    height = asset.data.root_pos_w[:, 2]
    jpos   = asset.data.joint_pos
    gz_b   = asset.data.projected_gravity_b[:, 2]

    sp_idx  = [i for i, n in enumerate(asset.joint_names) if "shoulder_pitch" in n]
    sp_mean = jpos[:, sp_idx].mean(dim=1) if sp_idx else None
    hand_ids = _get_hand_ids(env)
    palm_z   = asset.data.body_pos_w[:, hand_ids, 2].min(dim=1).values if hand_ids else None

    ep_idx  = [i for i, n in enumerate(asset.joint_names) if "elbow_pitch" in n]
    ep_mean = jpos[:, ep_idx].mean(dim=1) if ep_idx else None
    hip_idx = [i for i, n in enumerate(asset.joint_names) if "hip_pitch" in n]
    knee_idx = [i for i, n in enumerate(asset.joint_names) if "knee" in n]
    hip_mean  = jpos[:, hip_idx].mean(dim=1) if hip_idx else None
    knee_mean = jpos[:, knee_idx].mean(dim=1) if knee_idx else None

    # --- 완전 추락 시 Phase 0으로 리셋 ---
    is_fallen = (height < 0.05) & (env._sphase > 0)
    env._sphase[is_fallen]         = 0
    env._sphase_counter[is_fallen] = 0

    # --- Phase 0→1: 발이 지면에 닿을 때까지 고관절/무릎 굽히기 ---
    in_p0 = (env._sphase == 0)
    if in_p0.any():
        try:
            sensor    = env.scene.sensors["feet_contact"]
            fn_all    = torch.norm(sensor.data.net_forces_w, dim=-1)
            feet_ct   = fn_all.gt(5.0).any(dim=-1)
        except Exception:
            feet_ct   = torch.ones(env.num_envs, dtype=torch.bool, device=env.device)
        p0_cond = feet_ct
        if hip_mean is not None:
            p0_cond = p0_cond & (hip_mean < -0.40)
        if knee_mean is not None:
            p0_cond = p0_cond & (knee_mean > 1.30)
        trying_p1  = in_p0 & p0_cond
        failing_p1 = in_p0 & ~p0_cond
        env._sphase_counter[trying_p1]  += 1
        env._sphase_counter[failing_p1]  = 0
        commit_p1 = trying_p1 & (env._sphase_counter >= PHASE_HOLD_STEPS)
        env._sphase[commit_p1]         = 1
        env._sphase_counter[commit_p1] = 0

    # --- Phase 1→2: 고관절/무릎 굽힘 완료 → 팔 단계 시작 ---
    in_p1   = (env._sphase == 1)
    p1_cond = torch.ones(env.num_envs, dtype=torch.bool, device=env.device)
    if hip_mean is not None:
        p1_cond = p1_cond & (hip_mean < -0.48)
    if knee_mean is not None:
        p1_cond = p1_cond & (knee_mean > 1.50)
    trying_p2  = in_p1 & p1_cond
    failing_p2 = in_p1 & ~p1_cond
    env._sphase_counter[trying_p2]  += 1
    env._sphase_counter[failing_p2]  = 0
    commit_p2 = trying_p2 & (env._sphase_counter >= PHASE_HOLD_STEPS)
    env._sphase[commit_p2]         = 2
    env._sphase_counter[commit_p2] = 0

    # --- Phase 2→3: sp + palm 연속 조건 (팔 뒤로 + 손바닥 지면) ---
    in_p2 = (env._sphase == 2)
    p2_cond = (height >= H_SUPINE)
    if sp_mean is not None:
        p2_cond = p2_cond & (sp_mean > SP_GATE_PHASE3)
    if palm_z is not None:
        p2_cond = p2_cond & (palm_z < PALM_GATE_PHASE3)
    trying_p3  = in_p2 & p2_cond
    failing_p3 = in_p2 & ~p2_cond
    env._sphase_counter[trying_p3]  += 1
    env._sphase_counter[failing_p3]  = 0
    commit_p3 = trying_p3 & (env._sphase_counter >= PHASE_HOLD_STEPS)
    env._sphase[commit_p3]         = 3
    env._sphase_counter[commit_p3] = 0

    # --- Phase 3→4: 팔꿈치 신전(펴짐) + 상체 더 세워짐 ---
    in_p3 = (env._sphase == 3)
    p3_cond = (height >= H_SITUP)   # 상체가 충분히 올라와야
    if ep_mean is not None:
        p3_cond = p3_cond & (ep_mean < EP_GATE_PHASE4)  # 팔꿈치 펴진 상태
    if sp_mean is not None:
        p3_cond = p3_cond & (sp_mean > 1.00)  # 팔 아직 뒤로 유지
    trying_p4  = in_p3 & p3_cond
    failing_p4 = in_p3 & ~p3_cond
    env._sphase_counter[trying_p4]  += 1
    env._sphase_counter[failing_p4]  = 0
    commit_p4 = trying_p4 & (env._sphase_counter >= PHASE_HOLD_STEPS)
    env._sphase[commit_p4]         = 4
    env._sphase_counter[commit_p4] = 0

    # --- Phase 4→5: 높이 기반 (스쿼트 자세 완성 → 기립) ---
    in_p4 = (env._sphase == 4)
    p4_cond = (height >= H_RISING)
    if gz_b is not None:
        p4_cond = p4_cond & (gz_b < TORSO_GATE_PHASE4)
    env._sphase[(in_p4) & p4_cond] = 5


def _phase(env) -> torch.Tensor:
    """보상·패널티 함수 전용: 연속 유지 방식 sustained phase 반환.

    env._sphase는 apply_getup_assist(이벤트)에서 _update_sustained_phase() 호출로 갱신됨.
    미갱신 상태(에피소드 첫 스텝)에는 Phase 1 반환.
    """
    if hasattr(env, '_sphase'):
        return env._sphase.clone()
    # fallback: 아직 초기화 전
    return torch.ones(env.num_envs, dtype=torch.long, device=env.device)


def _get_hand_ids(env) -> list:
    """손바닥/전완 body ID 캐시 반환. 패턴 순서대로 탐색."""
    key = id(env.scene["robot"])
    if key in _HAND_BODY_CACHE:
        return _HAND_BODY_CACHE[key]
    asset = env.scene["robot"]
    for pattern in [".*_palm_link", ".*_hand_link", ".*_wrist_link", ".*rubber_hand", ".*_elbow_roll_link", ".*_elbow_link"]:
        try:
            ids, _ = asset.find_bodies(pattern)
            if ids:
                _HAND_BODY_CACHE[key] = list(ids)
                return _HAND_BODY_CACHE[key]
        except Exception:
            continue
    _HAND_BODY_CACHE[key] = []
    return []


def get_assist_strength(phase: torch.Tensor) -> torch.Tensor:
    """Phase별 보조력 강도. Phase 0-1 = 0 (누운 상태 외력 없음)."""
    s = torch.zeros_like(phase, dtype=torch.float)
    s[phase == 0] = 0.00  # Phase 0: 일자 누운 자세, 외력 없음
    s[phase == 1] = 0.00  # Phase 1: 발 착지 후 자세 정렬, 외력 없음
    s[phase == 2] = 0.70
    s[phase == 3] = 0.60
    s[phase == 4] = 0.45
    return s


def get_phase_target_height(phase: torch.Tensor) -> torch.Tensor:
    """Phase별 목표 골반 높이."""
    t = torch.full_like(phase, fill_value=H_TARGET, dtype=torch.float)
    t[phase == 0] = H_SUPINE  # Phase 0: 일자 누운 자세 → 굽히기 목표
    t[phase == 1] = H_SUPINE
    t[phase == 2] = H_SITUP
    t[phase == 3] = H_CROUCH
    t[phase == 4] = H_RISING
    return t


PHASE_TARGETS = {
    0: [  # FLAT: 고관절/무릎 완전히 일자로 펴진 채 누운 자세 → 굽히기
        # 시작: hip=0, knee=0 (일자) → 목표: 발이 지면에 닿는 각도까지 굽히기
        ("hip_pitch",     -0.55),
        ("knee",           1.75),
        ("hip_roll",       0.10),
        ("hip_yaw",        0.00),
        ("ankle_pitch",   -0.10),
        ("ankle_roll",     0.00),
        ("torso",          0.00),
        ("shoulder_pitch",  0.00),
        ("shoulder_roll",   0.15),
        ("shoulder_yaw",    0.00),
        ("elbow_pitch",    0.20),
        ("elbow_roll",     0.00),
    ],
    1: [  # SUPINE: 고관절/무릎 굽히기 — 발바닥 지면 밀착 유지
        # 기하학 계산: body_h=0.12m, femur=0.42m, tibia=0.40m
        # hip=-0.55, knee=1.75 → foot_z ≈ 0 (발이 지면에 닿음)
        # hip > -0.64 rad 이상에서만 발 접지 가능 (초과 시 기하학적 불가능)
        ("hip_pitch",     -0.55),
        ("knee",           1.75),
        ("hip_roll",       0.10),
        ("hip_yaw",        0.00),
        ("ankle_pitch",   -0.10),
        ("ankle_roll",     0.00),
        ("torso",          0.00),
        ("shoulder_pitch",  0.00),
        ("shoulder_roll",   0.15),
        ("shoulder_yaw",    0.00),
        ("elbow_pitch",    0.20),
        ("elbow_roll",     0.00),
    ],
    2: [  # SITUP: 팔 뒤로 + 발바닥 접지 유지 상태에서 상체 15-25° 세우기
        # hip=-0.60, knee=1.90: 발바닥 접지 가능한 최대 굴곡 (기하학 한계 ≈ hip -0.64)
        ("hip_pitch",     -0.60),
        ("knee",           1.90),
        ("hip_roll",       0.10),
        ("hip_yaw",        0.00),
        ("ankle_pitch",   -0.10),
        ("ankle_roll",     0.00),
        ("torso",          0.00),
        ("shoulder_pitch", +1.40),
        ("shoulder_roll",   0.00),
        ("shoulder_yaw",    0.00),
        ("elbow_pitch",    0.40),
        ("elbow_roll",     0.00),
    ],
    3: [  # ELBOW_EXT: 팔꿈치를 펴 지면을 밀어 상체 60-70° 세우기 (팔 여전히 뒤로)
        ("hip_pitch",     -1.80),  # 고관절 최대 굴곡
        ("knee",           1.80),  # 무릎 최대 굴곡
        ("hip_roll",       0.12),
        ("hip_yaw",        0.00),
        ("ankle_pitch",   -0.10),
        ("ankle_roll",     0.00),
        ("torso",          0.00),
        ("shoulder_pitch", +1.40),  # v42: 팔 여전히 뒤로! (Phase 2와 동일 — 팔꿈치만 신전)
        ("shoulder_roll",   0.00),
        ("shoulder_yaw",    0.00),
        ("elbow_pitch",    0.00),   # v42: 팔꿈치 완전 신전 — 손으로 지면 밀어 상체 세우기
        ("elbow_roll",     0.00),
    ],
    4: [  # SQUAT: 펴진 팔을 앞으로 스윙(손가락 지면 끌기) + 최대 스쿼트 → 쪼그려 앉기
        ("hip_pitch",     -1.80),  # 최대 굴곡 — COM 전방 이동 + 쪼그려 앉기
        ("knee",           1.80),  # 최대 굴곡
        ("hip_roll",       0.12),
        ("hip_yaw",        0.00),
        ("ankle_pitch",   -0.25),  # 발목 배굴 — 쪼그려 앉기 시 필요
        ("ankle_roll",     0.00),
        ("torso",          0.00),
        ("shoulder_pitch",  0.00),  # 팔 앞으로 스윙 (손가락 지면 끌며 → COM 전방 이동)
        ("shoulder_roll",  0.10),
        ("shoulder_yaw",   0.00),
        ("elbow_pitch",    0.00),   # 완전 일직선 팔로 앞으로 스윙
        ("elbow_roll",     0.00),
    ],
    5: [  # STAND: G1 MIMIC 기립 자세
        ("hip_pitch",     -0.312),
        ("knee",           0.669),
        ("hip_roll",       0.12),
        ("hip_yaw",        0.00),
        ("ankle_pitch",   -0.363),
        ("ankle_roll",     0.00),
        ("torso",          0.00),
        ("shoulder_pitch", 0.20),
        ("shoulder_roll",  0.20),
        ("shoulder_yaw",   0.00),
        ("elbow_pitch",    0.60),
        ("elbow_roll",     0.00),
    ],
}

_TARGET_CACHE: dict = {}


def get_current_phase(env) -> dict:
    return {"phase": _phase(env)}


def _build_target_tensors(env) -> dict:
    asset  = env.scene["robot"]
    jnames = asset.joint_names
    n      = len(jnames)
    result = {}
    for p_num, joints in PHASE_TARGETS.items():
        t = torch.zeros(n, device=env.device)
        for keyword, val in joints:
            for i, name in enumerate(jnames):
                if keyword in name:
                    if keyword in ("shoulder_roll", "hip_roll") and "right" in name:
                        t[i] = -val
                    else:
                        t[i] = val
        result[p_num] = t
    return result


def get_target_tensors(env) -> dict:
    key = id(env.scene["robot"])
    if key not in _TARGET_CACHE:
        _TARGET_CACHE[key] = _build_target_tensors(env)
    return _TARGET_CACHE[key]


def apply_getup_assist(env, env_ids, asset_cfg: SceneEntityCfg):
    """Phase 적응형 기립 보조력 + 자세 보정 토크.

    v40 수직력 정책 (공중부양 방지):
    Phase 1  : 수직력 0%   (누운 상태 절대 HoST 부양 금지 — 지렛대 효과 원천 차단)
    Phase 2  : 수직력 0~40% (발이 지면에 닿아있을 때만, 팔 뒤로 가면 최대 40%)
    Phase 3  : 수직력 55%
    Phase 4  : 수직력 110%
    Phase 5  : 수직 리프트 없음, 약한 pitch/roll 보정
    roll/yaw 보정 토크: 전 Phase 공통 (자세 안정화)
    pitch 보정 토크   : Phase 3+ (Phase 1-2는 팔이 맡아야 함)
    """
    # sustained phase 갱신 (전체 env, 매 스텝)
    _update_sustained_phase(env)

    asset     = env.scene[asset_cfg.name]
    root_pos  = asset.data.root_pos_w[env_ids]
    root_quat = asset.data.root_quat_w[env_ids]
    root_lvel = asset.data.root_lin_vel_w[env_ids]
    root_avel = asset.data.root_ang_vel_w[env_ids]

    height   = root_pos[:, 2]
    phase    = env._sphase[env_ids]          # sustained phase 사용
    strength = get_assist_strength(phase)
    target_h = get_phase_target_height(phase)

    n_env     = len(env_ids)
    forces    = torch.zeros((n_env, asset.num_bodies, 3), device=env.device)
    torques   = torch.zeros((n_env, asset.num_bodies, 3), device=env.device)
    torso_idx = asset_cfg.body_ids[0]  # type: ignore[index]

    w = root_quat[:, 0]; x = root_quat[:, 1]
    y = root_quat[:, 2]; z = root_quat[:, 3]

    roll  = torch.atan2(2.0 * (w * x + y * z), 1.0 - 2.0 * (x * x + y * y))
    pitch = torch.asin(torch.clamp(2.0 * (w * y - z * x), -1.0, 1.0))
    yaw   = torch.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))

    MASS    = 45.0
    gcomp   = MASS * 9.81 * strength
    herr    = torch.clamp(target_h - height, min=0.0)
    lift    = 150.0 * herr * strength
    damp    = 25.0 * root_lvel[:, 2] * strength
    total_z = torch.clamp(gcomp + lift - damp, 0.0, 300.0)

    host_scale = getattr(env, 'host_strength_scale', 0.25)

    # Phase 1: strength=0이므로 total_z=0, 모든 토크=0 — 외력 없음
    p2 = (phase == 2).float()
    p3 = (phase == 3).float()
    p4 = (phase == 4).float()

    # Phase 2: 발 접촉 시만 최소 수직력 (0.08)
    try:
        sensor    = env.scene.sensors["feet_contact"]
        fn_all    = torch.norm(sensor.data.net_forces_w, dim=-1)
        feet_cond = (fn_all.max(dim=-1).values > 5.0)[env_ids].float()
    except Exception:
        feet_cond = torch.ones(n_env, device=env.device)

    forces[:, torso_idx, 2] = total_z * (0.08 * p2 * feet_cond + 0.35 * p3 + 0.85 * p4) * host_scale

    tq_roll = -90.0 * roll * strength - 12.0 * root_avel[:, 0] * strength
    torques[:, torso_idx, 0] = torch.clamp(tq_roll, -120.0, 120.0) * host_scale

    tq_yaw = -150.0 * yaw * strength - 25.0 * root_avel[:, 2] * strength
    torques[:, torso_idx, 2] = torch.clamp(tq_yaw, -180.0, 180.0) * host_scale

    # pitch 토크: Phase 2+만 (Phase 1 이미 strength=0)
    pitch_scale = (phase >= 2).float()
    tq_pitch = torch.clamp(-60.0 * pitch * strength - 6.0 * root_avel[:, 1] * strength, -80.0, 80.0)
    torques[:, torso_idx, 1] = tq_pitch * pitch_scale * host_scale

    # Phase 5: 약한 자세 보정 토크
    ASSIST5 = 0.40
    p5      = (phase == 5).float()
    torques[:, torso_idx, 1] += torch.clamp(-80.0 * pitch * ASSIST5 - 12.0 * root_avel[:, 1] * ASSIST5, -100.0, 100.0) * p5 * host_scale
    torques[:, torso_idx, 0] += torch.clamp(-80.0 * roll  * ASSIST5 - 12.0 * root_avel[:, 0] * ASSIST5, -100.0, 100.0) * p5 * host_scale

    asset.set_external_force_and_torque(forces, torques, env_ids=env_ids, is_global=True)


def reward_phase_pose(env) -> torch.Tensor:
    """Phase별 목표 자세 트래킹. r = exp(-8 * mean((q - q_target)^2))"""
    asset   = env.scene["robot"]
    jpos    = asset.data.joint_pos
    phase   = _phase(env)
    targets = get_target_tensors(env)

    reward = torch.zeros(env.num_envs, device=env.device)
    for p in range(0, 6):  # Phase 0 포함
        mask = phase == p
        if not mask.any():
            continue
        dev = torch.mean(torch.square(jpos[mask] - targets[p].unsqueeze(0)), dim=1)
        reward[mask] = torch.exp(-dev * 8.0)
    return reward


def reward_height_progress(env) -> torch.Tensor:
    """Phase 2+: 발 접촉 조건부 골반 높이 보상.
    Phase 1 제외 — 누운 상태 목표 높이(H_SUPINE=0.26m)가 실제 높이(~0.10m)보다 높아
    Phase 1에서 높이 보상을 주면 공중부양 방향 gradient 발생.
    """
    asset   = env.scene["robot"]
    sensor  = env.scene.sensors["feet_contact"]
    height  = asset.data.root_pos_w[:, 2]
    phase   = _phase(env)

    reward      = torch.zeros(env.num_envs, device=env.device)
    mask        = (phase >= 2)  # Phase 1 제외
    if not mask.any():
        return reward

    tgt_h       = get_phase_target_height(phase)
    fn          = torch.norm(sensor.data.net_forces_w, dim=-1)
    any_contact = fn.gt(5.0).any(dim=-1).float()

    min_h   = 0.05
    blend_h = tgt_h * 0.75
    linear  = torch.clamp((height - min_h) / (blend_h - min_h + 1e-6), 0.0, 1.0)
    gauss   = torch.exp(-torch.square(height - tgt_h) / 0.045)
    bv      = torch.exp(-torch.square(blend_h - tgt_h) / 0.045)
    below   = (height < blend_h).float()
    h_rew   = below * (linear * bv) + (1.0 - below) * gauss

    reward[mask] = (h_rew * any_contact)[mask]
    return reward


def reward_upright(env) -> torch.Tensor:
    """상체 직립 보상. r = clamp(-g_z, 0, 1)"""
    gz = env.scene["robot"].data.projected_gravity_b[:, 2]
    return torch.clamp(-gz, 0.0, 1.0)


def reward_feet_contact(env) -> torch.Tensor:
    """양발 동시 접지 보상."""
    fn = torch.norm(env.scene.sensors["feet_contact"].data.net_forces_w, dim=-1)
    return ((fn[:, 0] > 8.0) & (fn[:, 1] > 8.0)).float()


def reward_arm_push(env) -> torch.Tensor:
    """Phase 2-4 팔 동작 전용 보상.
    Phase 2: shoulder_pitch→+1.40 (팔 뒤로, 손바닥 지면 접촉) + elbow_pitch→0.40 (구부린 채)
    Phase 3: elbow_pitch→0.00 (팔꿈치 신전으로 지면 밀기) — shoulder_pitch는 +1.40 유지 (아직 뒤로!)
    Phase 4: shoulder_pitch→0.00 (팔 앞으로 스윙) + elbow_pitch→0.00 유지
    v42: Phase 3 = elbow 신전으로 상체 밀어 올리기 (어깨는 그대로 뒤로 고정)
    """
    asset  = env.scene["robot"]
    jpos   = asset.data.joint_pos
    phase  = _phase(env)

    reward = torch.zeros(env.num_envs, device=env.device)
    sp_idx = [i for i, n in enumerate(asset.joint_names) if "shoulder_pitch" in n]
    ep_idx = [i for i, n in enumerate(asset.joint_names) if "elbow_pitch" in n]
    if not sp_idx or not ep_idx:
        return reward

    m2 = (phase == 2)
    if m2.any():
        sp = jpos[m2][:, sp_idx].mean(dim=1)
        ep = jpos[m2][:, ep_idx].mean(dim=1)
        sp_rew = torch.exp(-torch.square(sp - 1.75) * 4.0)   # 팔 뒤로 (목표 +1.75 = 100°)
        ep_rew = torch.exp(-torch.square(ep - 1.00) * 4.0)   # 팔꿈치 57° 굽힘 (목표 1.00)
        reward[m2] = 0.6 * sp_rew + 0.4 * ep_rew

    m3 = (phase == 3)
    if m3.any():
        sp = jpos[m3][:, sp_idx].mean(dim=1)
        ep = jpos[m3][:, ep_idx].mean(dim=1)
        sp_rew = torch.exp(-torch.square(sp - 1.40) * 6.0)   # 어깨 여전히 뒤로 유지 (+1.40)
        ep_rew = torch.exp(-torch.square(ep) * 10.0)          # 팔꿈치 완전 신전 (목표 0.00)
        reward[m3] = 0.4 * sp_rew + 0.6 * ep_rew

    m4 = (phase == 4)
    if m4.any():
        sp = jpos[m4][:, sp_idx].mean(dim=1)
        ep = jpos[m4][:, ep_idx].mean(dim=1)
        sp_rew = torch.exp(-torch.square(sp) * 4.0)           # 팔 앞으로 스윙 (목표 0.00)
        ep_rew = torch.exp(-torch.square(ep) * 10.0)          # 팔꿈치 신전 유지 (목표 0.00)
        reward[m4] = 0.6 * sp_rew + 0.4 * ep_rew

    return reward


def reward_com_over_feet(env) -> torch.Tensor:
    """Phase 4~5: 무게중심 정렬 보상. r = exp(-20 * |pitch|)"""
    asset  = env.scene["robot"]
    phase  = _phase(env)

    reward = torch.zeros(env.num_envs, device=env.device)
    mask   = phase >= 4
    if not mask.any():
        return reward

    quat = asset.data.root_quat_w[mask]
    w_, x_, y_, z_ = quat[:, 0], quat[:, 1], quat[:, 2], quat[:, 3]
    pitch = torch.asin(torch.clamp(2.0 * (w_ * y_ - z_ * x_), -1.0, 1.0))
    reward[mask] = torch.exp(-torch.abs(pitch) * 20.0)
    return reward


def reward_perfect_stand(env) -> torch.Tensor:
    """Phase 5 완전 기립 보너스 — 높이 + 직립 + 자세 + 양발 접지."""
    asset  = env.scene["robot"]
    height = asset.data.root_pos_w[:, 2]
    phase  = _phase(env)
    gz     = asset.data.projected_gravity_b[:, 2]
    jpos   = asset.data.joint_pos
    sensor = env.scene.sensors["feet_contact"]

    r  = torch.zeros(env.num_envs, device=env.device)
    m5 = phase == 5
    if not m5.any():
        return r

    targets      = get_target_tensors(env)
    dev          = torch.mean(torch.square(jpos[m5] - targets[5].unsqueeze(0)), dim=1)
    h_ok         = torch.abs(height[m5] - H_TARGET) < 0.05
    upright_ok   = gz[m5] < -0.98
    pose_ok      = dev < 0.04
    fn           = torch.norm(sensor.data.net_forces_w, dim=-1)
    both_feet_ok = (fn[m5, 0] > 20.0) & (fn[m5, 1] > 20.0)
    r[m5] = (h_ok & upright_ok & pose_ok & both_feet_ok).float()
    return r


def reward_flat_feet(env) -> torch.Tensor:
    """Phase 1~5: 발바닥 지면 밀착 보상 — Phase 1 포함 전 과정 내내 발바닥 평행 유지."""
    asset     = env.scene["robot"]
    phase     = _phase(env)
    reward    = torch.zeros(env.num_envs, device=env.device)
    mask      = (phase >= 1) & (phase <= 5)  # v42: Phase 1도 포함 (발바닥 지면 이탈 방지)
    if not mask.any():
        return reward
    jpos      = asset.data.joint_pos
    ankle_idx = [i for i, n in enumerate(asset.joint_names) if "ankle_pitch" in n]
    if not ankle_idx:
        return reward
    ankle_dev = torch.abs(jpos[:, ankle_idx]).mean(dim=1)
    reward[mask] = torch.exp(-15.0 * ankle_dev[mask])
    return reward


def reward_knee_extension(env) -> torch.Tensor:
    """Phase 4 무릎 펴기 보상."""
    asset    = env.scene["robot"]
    phase    = _phase(env)
    reward   = torch.zeros(env.num_envs, device=env.device)
    mask     = (phase == 4)
    if not mask.any():
        return reward
    jpos     = asset.data.joint_pos
    knee_idx = [i for i, n in enumerate(asset.joint_names) if "knee" in n]
    if not knee_idx:
        return reward
    knee_mean = torch.abs(jpos[:, knee_idx]).mean(dim=1)
    reward[mask] = torch.exp(-5.0 * knee_mean[mask])
    return reward



def penalty_yaw(env) -> torch.Tensor:
    """몸통 yaw 회전 패널티 — Phase 1-2 완화."""
    asset = env.scene["robot"]
    q     = asset.data.root_quat_w
    w, x, y, z = q[:, 0], q[:, 1], q[:, 2], q[:, 3]
    yaw   = torch.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))
    phase = _phase(env)
    scale = torch.where(phase <= 2,
                        torch.tensor(0.1, device=env.device),
                        torch.tensor(1.0, device=env.device))
    return torch.square(yaw) * scale


def penalty_hip_yaw(env) -> torch.Tensor:
    """hip_yaw 관절 0 유지 패널티."""
    asset = env.scene["robot"]
    jpos  = asset.data.joint_pos
    idx   = [i for i, n in enumerate(asset.joint_names) if "hip_yaw" in n]
    if not idx:
        return torch.zeros(env.num_envs, device=env.device)
    return torch.sum(torch.square(jpos[:, idx]), dim=1)


def penalty_roll(env) -> torch.Tensor:
    """몸통 roll 패널티 — v12 값: Phase1=0.05, Phase2=0.20, 이후=1.0."""
    asset = env.scene["robot"]
    q     = asset.data.root_quat_w
    w, x, y, z = q[:, 0], q[:, 1], q[:, 2], q[:, 3]
    roll  = torch.atan2(2.0 * (w * x + y * z), 1.0 - 2.0 * (x * x + y * y))
    phase = _phase(env)
    scale = torch.where(phase == 1, torch.tensor(0.05, device=env.device),
                        torch.where(phase == 2, torch.tensor(0.20, device=env.device),
                                    torch.tensor(1.0,  device=env.device)))
    return torch.square(roll) * scale


def penalty_asymmetry(env) -> torch.Tensor:
    """좌우 관절 대칭 패널티."""
    asset = env.scene["robot"]
    jpos  = asset.data.joint_pos
    nidx  = {n: i for i, n in enumerate(asset.joint_names)}
    PAIRS = [
        ("left_hip_pitch_joint",      "right_hip_pitch_joint"),
        ("left_knee_joint",           "right_knee_joint"),
        ("left_ankle_pitch_joint",    "right_ankle_pitch_joint"),
        ("left_shoulder_pitch_joint", "right_shoulder_pitch_joint"),
        ("left_elbow_pitch_joint",    "right_elbow_pitch_joint"),
        ("left_elbow_roll_joint",     "right_elbow_roll_joint"),
    ]
    total = torch.zeros(env.num_envs, device=env.device)
    for l, r in PAIRS:
        if l in nidx and r in nidx:
            total += torch.abs(jpos[:, nidx[l]] - jpos[:, nidx[r]])
    lsr = "left_shoulder_roll_joint"
    rsr = "right_shoulder_roll_joint"
    if lsr in nidx and rsr in nidx:
        total += torch.abs(jpos[:, nidx[lsr]] + jpos[:, nidx[rsr]])
    return total


def penalty_airborne(env) -> torch.Tensor:
    """미접지 + 높이 > 0.4m 패널티."""
    asset  = env.scene["robot"]
    fn     = torch.norm(env.scene.sensors["feet_contact"].data.net_forces_w, dim=-1)
    no_ct  = (~fn.gt(5.0).any(dim=-1)).float()
    high   = (asset.data.root_pos_w[:, 2] > 0.40).float()
    return no_ct * high


def penalty_feet_off_ground(env) -> torch.Tensor:
    """Phase 1+: 발바닥 지면 이탈 패널티 — 누운 상태부터 전 Phase 동일 강도."""
    sensor    = env.scene.sensors["feet_contact"]
    fn        = torch.norm(sensor.data.net_forces_w, dim=-1)
    left_off  = (fn[:, 0] < 5.0).float()
    right_off = (fn[:, 1] < 5.0).float()
    return left_off + right_off  # Phase 1 포함 항상 적용


def penalty_z_velocity(env) -> torch.Tensor:
    """수직 속도 과도 패널티."""
    vz = env.scene["robot"].data.root_lin_vel_w[:, 2]
    return torch.clamp(torch.abs(vz) - 0.8, min=0.0) ** 2


def penalty_torso(env) -> torch.Tensor:
    """torso_joint 0 유지 패널티."""
    asset = env.scene["robot"]
    jpos  = asset.data.joint_pos
    idx   = [i for i, n in enumerate(asset.joint_names) if n == "torso_joint"]
    if not idx:
        return torch.zeros(env.num_envs, device=env.device)
    return torch.square(jpos[:, idx[0]])


def penalty_early_rising(env) -> torch.Tensor:
    """Phase 1-3에서 무릎/고관절 조기 신전 억제.
    Phase 1-2: 강한 패널티, Phase 3: 약한 패널티 (30%)
    """
    asset  = env.scene["robot"]
    jpos   = asset.data.joint_pos
    phase  = _phase(env)

    knee_idx = [i for i, n in enumerate(asset.joint_names) if "knee" in n]
    hip_idx  = [i for i, n in enumerate(asset.joint_names) if "hip_pitch" in n]

    if not knee_idx or not hip_idx:
        return torch.zeros(env.num_envs, device=env.device)

    knee_mean = torch.abs(jpos[:, knee_idx]).mean(dim=1)
    hip_mean  = torch.abs(jpos[:, hip_idx]).mean(dim=1)

    early12 = (phase <= 2).float()
    knee_pen12 = torch.clamp(0.80 - knee_mean, min=0.0).pow(2)
    hip_pen12  = torch.clamp(0.50 - hip_mean,  min=0.0).pow(2)
    pen12 = (knee_pen12 + hip_pen12) * early12

    early3 = (phase == 3).float()
    knee_pen3 = torch.clamp(0.40 - knee_mean, min=0.0).pow(2)
    hip_pen3  = torch.clamp(0.25 - hip_mean,  min=0.0).pow(2)
    pen3 = (knee_pen3 + hip_pen3) * early3 * 0.3

    return pen12 + pen3


def penalty_arm_forward_phase2(env) -> torch.Tensor:
    """Phase 2에서 팔이 뒤로 충분히 안 가는 것 억제.
    v38: sp < +1.10이면 패널티 — +1.10 이상 뒤로 돌려야 패널티 소멸 (양수=뒤로).
    """
    asset  = env.scene["robot"]
    jpos   = asset.data.joint_pos
    phase  = _phase(env)
    mask = (phase == 2).float()
    sp_idx = [i for i, n in enumerate(asset.joint_names) if "shoulder_pitch" in n]
    if not sp_idx:
        return torch.zeros(env.num_envs, device=env.device)

    sp_mean = jpos[:, sp_idx].mean(dim=1)
    pen = torch.clamp(1.10 - sp_mean, min=0.0).pow(2)  # v38: +1.10 이상으로 가야 패널티 없음
    return pen * mask


def penalty_arm_not_used(env) -> torch.Tensor:
    """Phase 2: shoulder_pitch가 뒤로 충분히 돌아가지 않으면 패널티.
    v42: Phase 1 제거 — Phase 1에서 팔 완전 고정(sp=0), Phase 2부터만 팔 뒤로 유도.
    """
    asset  = env.scene["robot"]
    jpos   = asset.data.joint_pos
    phase  = _phase(env)
    mask = (phase == 2).float()  # v42: Phase 2만 (Phase 1에서는 팔 움직이지 않음)
    sp_idx = [i for i, n in enumerate(asset.joint_names) if "shoulder_pitch" in n]
    if not sp_idx:
        return torch.zeros(env.num_envs, device=env.device)

    sp_mean = jpos[:, sp_idx].mean(dim=1)
    pen = torch.clamp(0.90 - sp_mean, min=0.0).pow(2)  # v38: sp<+0.90이면 패널티 (뒤로 안 돌아감)
    return pen * mask


def reward_shoulder_progress_phase2(env) -> torch.Tensor:
    """Phase 2: shoulder_pitch가 뒤로 갈수록 선형 보상.
    sp=0.0 → r=0.0, sp=+1.40 → r=1.0.
    v42: Phase 1 제거 — Phase 1에서 팔 고정(sp=0), Phase 2부터만 팔 회전 유도.
    """
    asset  = env.scene["robot"]
    jpos   = asset.data.joint_pos
    phase  = _phase(env)
    reward = torch.zeros(env.num_envs, device=env.device)
    mask   = (phase == 2)  # v42: Phase 2만
    if not mask.any():
        return reward
    sp_idx = [i for i, n in enumerate(asset.joint_names) if "shoulder_pitch" in n]
    if not sp_idx:
        return reward
    sp_mean = jpos[mask][:, sp_idx].mean(dim=1)
    rew = torch.clamp(sp_mean / 1.75, 0.0, 1.0)  # sp=+1.75(100°) 달성 시 r=1.0
    reward[mask] = rew
    return reward


def penalty_squat_backward_lean(env) -> torch.Tensor:
    """Phase 4-5: 상체가 뒤로 기울어진 쪼그려 앉기 패널티.
    쪼그려 앉은 자세(Phase 4)에서 상체가 뒤로 기울면 엉덩이가 뒤로 빠짐.
    pitch > 0.10 rad (뒤로 기울기) 이상이면 패널티.
    수식: p = clamp(pitch - 0.10, 0)^2 × (phase >= 4)
    """
    asset  = env.scene["robot"]
    phase  = _phase(env)
    mask   = (phase >= 4).float()

    q = asset.data.root_quat_w
    w, x, y, z = q[:, 0], q[:, 1], q[:, 2], q[:, 3]
    pitch = torch.asin(torch.clamp(2.0 * (w * y - z * x), -1.0, 1.0))
    pen = torch.clamp(pitch - 0.10, min=0.0).pow(2)  # 뒤로 0.10 rad 이상 기울면 패널티
    return pen * mask


def penalty_arm_elevation(env) -> torch.Tensor:
    """Phase 1-4에서 shoulder_roll 과도 억제. Phase2 목표 0.80 허용, 0.90 초과만 차단."""
    asset  = env.scene["robot"]
    jpos   = asset.data.joint_pos
    phase  = _phase(env)
    active = (phase <= 4).float()
    sr_idx = [i for i, n in enumerate(asset.joint_names) if "shoulder_roll" in n]
    if not sr_idx:
        return torch.zeros(env.num_envs, device=env.device)

    MAX_ROLL = 0.90  # 0.90 초과 시 패널티 — Phase2 목표 0.80 허용 (v33: 0.70→0.90)
    sr_abs   = torch.abs(jpos[:, sr_idx]).mean(dim=1)
    pen      = torch.clamp(sr_abs - MAX_ROLL, min=0.0).pow(2)
    return pen * active



def penalty_leg_spread(env) -> torch.Tensor:
    """다리 모아짐 방지."""
    asset = env.scene["robot"]
    jpos  = asset.data.joint_pos
    nidx  = {n: i for i, n in enumerate(asset.joint_names)}
    lname, rname = "left_hip_roll_joint", "right_hip_roll_joint"
    if lname not in nidx or rname not in nidx:
        return torch.zeros(env.num_envs, device=env.device)
    lv = jpos[:, nidx[lname]]
    rv = jpos[:, nidx[rname]]
    return torch.clamp(0.06 - lv, min=0.0).pow(2) + torch.clamp(rv + 0.06, min=0.0).pow(2)


def penalty_arm_spread(env) -> torch.Tensor:
    """Phase 1-3 팔 모아짐/엉킴 방지."""
    asset  = env.scene["robot"]
    jpos   = asset.data.joint_pos
    phase  = _phase(env)
    nidx   = {n: i for i, n in enumerate(asset.joint_names)}
    lname, rname = "left_shoulder_roll_joint", "right_shoulder_roll_joint"
    if lname not in nidx or rname not in nidx:
        return torch.zeros(env.num_envs, device=env.device)
    lv  = jpos[:, nidx[lname]]
    rv  = jpos[:, nidx[rname]]
    pen = torch.clamp(0.10 - lv, min=0.0).pow(2) + torch.clamp(rv + 0.10, min=0.0).pow(2)
    return pen * (phase <= 3).float()


def penalty_shoulder_yaw(env) -> torch.Tensor:
    """shoulder_yaw 비틀림 억제."""
    asset = env.scene["robot"]
    jpos  = asset.data.joint_pos
    idx   = [i for i, n in enumerate(asset.joint_names) if "shoulder_yaw" in n]
    if not idx:
        return torch.zeros(env.num_envs, device=env.device)
    return torch.sum(torch.square(jpos[:, idx]), dim=1)


def penalty_hip_yaw_extreme(env) -> torch.Tensor:
    """hip_yaw 극단값 억제 — Phase 2+에서 |hip_yaw| > 0.15rad 패널티."""
    asset  = env.scene["robot"]
    jpos   = asset.data.joint_pos
    phase  = _phase(env)
    idx    = [i for i, n in enumerate(asset.joint_names) if "hip_yaw" in n]
    if not idx:
        return torch.zeros(env.num_envs, device=env.device)
    mask = (phase >= 2).float()
    return torch.sum(torch.clamp(torch.abs(jpos[:, idx]) - 0.15, min=0.0).pow(2), dim=1) * mask


def penalty_elbow_hyperextension(env) -> torch.Tensor:
    """전 Phase: 팔꿈치 역방향 꺾임(hyperextension) 차단.
    elbow_pitch < 0.05 → 강한 패널티. Phase 1 포함 전 구간 적용.
    """
    asset  = env.scene["robot"]
    jpos   = asset.data.joint_pos
    ep_idx = [i for i, n in enumerate(asset.joint_names) if "elbow_pitch" in n]
    if not ep_idx:
        return torch.zeros(env.num_envs, device=env.device)
    ep_mean = jpos[:, ep_idx].mean(dim=1)
    return torch.clamp(0.05 - ep_mean, min=0.0).pow(2)


def penalty_elbow_pitch_phase12(env) -> torch.Tensor:
    """Phase 1-2: elbow_pitch를 PHASE_TARGETS 목표값으로 고정.
    Phase 1: ep 목표 0.20 (기본 자세 유지)
    Phase 2: ep 목표 0.40 (구부린 눕기 자세 — PHASE_TARGETS[2]와 일치)
    """
    asset  = env.scene["robot"]
    jpos   = asset.data.joint_pos
    phase  = _phase(env)
    ep_idx = [i for i, n in enumerate(asset.joint_names) if "elbow_pitch" in n]
    if not ep_idx:
        return torch.zeros(env.num_envs, device=env.device)
    ep_mean = jpos[:, ep_idx].mean(dim=1)
    pen = torch.zeros(env.num_envs, device=env.device)
    m1 = (phase == 1)
    if m1.any():
        pen[m1] = torch.square(ep_mean[m1] - 0.20) * 8.0
    m2 = (phase == 2)
    if m2.any():
        pen[m2] = torch.square(ep_mean[m2] - 1.00) * 6.0  # Phase 2 목표 ep=1.00(57°굽힘)
    return pen


def penalty_shoulder_pitch_forward(env) -> torch.Tensor:
    """Phase 2: shoulder_pitch 음수 방향 차단.

    v42: Phase 1 완전 제거 — Phase 1은 팔 고정(sp=0), 어떤 방향이든 강제 없음.
    Phase 2: sp < 0 이면 패널티 (팔이 앞에 있는 것 완전 차단)
    """
    asset  = env.scene["robot"]
    jpos   = asset.data.joint_pos
    phase  = _phase(env)
    sp_idx = [i for i, n in enumerate(asset.joint_names) if "shoulder_pitch" in n]
    if not sp_idx:
        return torch.zeros(env.num_envs, device=env.device)
    sp_mean = jpos[:, sp_idx].mean(dim=1)

    reward = torch.zeros(env.num_envs, device=env.device)
    m2 = (phase == 2)
    if m2.any():
        reward[m2] = torch.clamp(-sp_mean[m2], min=0.0).pow(2) * 4.0  # sp<0이면 패널티
    return reward


def penalty_elbow_overbend(env) -> torch.Tensor:
    """Phase 2: elbow_pitch > 1.5 (팔꿈치 과도 굽힘) 억제.

    Phase 2 목표는 elbow_pitch=1.00(57°굽힘). 1.5 이상 굽히는 것만 차단.
    """
    asset  = env.scene["robot"]
    jpos   = asset.data.joint_pos
    phase  = _phase(env)
    mask   = (phase == 2).float()
    ep_idx = [i for i, n in enumerate(asset.joint_names) if "elbow_pitch" in n]
    if not ep_idx:
        return torch.zeros(env.num_envs, device=env.device)
    ep_mean = jpos[:, ep_idx].mean(dim=1)
    pen = torch.clamp(ep_mean - 1.5, min=0.0).pow(2)
    return pen * mask


def penalty_ankle_pitch_positive(env) -> torch.Tensor:
    """Phase 1-4: ankle_pitch > 0 (발꿈치만 닿는 자세) 강력 차단.

    ankle_pitch > 0이면 발끝이 들리고 발꿈치만 지면에 닿음 → 발바닥 전체 밀착 불가.
    """
    asset  = env.scene["robot"]
    jpos   = asset.data.joint_pos
    phase  = _phase(env)
    mask   = (phase >= 1) & (phase <= 4)
    ap_idx = [i for i, n in enumerate(asset.joint_names) if "ankle_pitch" in n]
    if not ap_idx:
        return torch.zeros(env.num_envs, device=env.device)
    ap_mean = jpos[:, ap_idx].mean(dim=1)
    pen = torch.clamp(ap_mean, min=0.0).pow(2) * 6.0
    return pen * mask.float()


def penalty_elbow_roll(env) -> torch.Tensor:
    """Phase 1-4: elbow_roll(전완 비틀기) 0 유지 강력 패널티.

    팔을 뒤로 돌리는 것은 shoulder_pitch 관절만으로 달성해야 함.
    elbow_roll을 회전시키면 팔꿈치 방향이 뒤집혀 상체 세우기 불가.
    |elbow_roll| > 0.05rad 이상이면 강한 이차 패널티.
    """
    asset  = env.scene["robot"]
    jpos   = asset.data.joint_pos
    phase  = _phase(env)
    mask   = (phase <= 4).float()
    er_idx = [i for i, n in enumerate(asset.joint_names) if "elbow_roll" in n]
    if not er_idx:
        return torch.zeros(env.num_envs, device=env.device)
    er_abs = torch.abs(jpos[:, er_idx]).mean(dim=1)
    pen = torch.clamp(er_abs - 0.05, min=0.0).pow(2)
    return pen * mask


def reward_upright_70deg(env) -> torch.Tensor:
    """Phase 3: 상체가 지면과 70° 이상 세워진 것 보상.

    projected_gravity_b[:, 2] 기준:
      gz = -1.0  → 완전 기립 (90°)
      gz = -0.34 → 70° (cos(20°))
      gz =  0.0  → 완전 수평 (0°)
    선형 보상: gz=-0.34 → r=0, gz=-1.0 → r=1.0
    """
    asset  = env.scene["robot"]
    phase  = _phase(env)
    gz_b   = asset.data.projected_gravity_b[:, 2]
    reward = torch.zeros(env.num_envs, device=env.device)
    mask   = (phase == 3)
    if not mask.any():
        return reward
    gz_clamp    = torch.clamp(-gz_b[mask] - 0.34, min=0.0) / 0.66
    reward[mask] = gz_clamp
    return reward


def penalty_forward_topple(env) -> torch.Tensor:
    """Phase 3: 팔 push-off 후 앞으로 넘어지는 것 방지.

    상체 pitch 각속도(body frame)가 앞방향으로 1.5 rad/s 초과 시 패널티.
    너무 빠른 push-off로 인한 앞으로 쏠림 억제.
    """
    asset  = env.scene["robot"]
    phase  = _phase(env)
    mask   = (phase == 3).float()
    avel   = asset.data.root_ang_vel_b[:, 1]   # body-frame pitch angular vel
    pen    = torch.clamp(avel - 1.5, min=0.0).pow(2)
    return pen * mask


def penalty_p3_slow_elbow(env) -> torch.Tensor:
    """Phase 3: 팔꿈치 신전이 너무 느린 것 패널티 (커리큘럼으로 점진 강화).

    ep > 0.30인 상태로 Phase 3에 머무르면 패널티.
    p3_elbow_pen_scale: 커리큘럼으로 0→3.0으로 점진 증가 (느린 신전에 더 강한 압박).
    """
    asset  = env.scene["robot"]
    phase  = _phase(env)
    mask   = (phase == 3).float()
    scale  = getattr(env, 'p3_elbow_pen_scale', 0.0)
    ep_idx = [i for i, n in enumerate(asset.joint_names) if "elbow_pitch" in n]
    if not ep_idx:
        return torch.zeros(env.num_envs, device=env.device)
    ep_mean = asset.data.joint_pos[:, ep_idx].mean(dim=1)
    pen     = torch.clamp(ep_mean - 0.30, min=0.0).pow(2)
    return pen * mask * scale


def curriculum_p3_elbow_pen(env, _env_ids, scale: float, num_steps: int) -> torch.Tensor:
    """Phase 3 팔꿈치 신전 속도 커리큘럼 — 점진적으로 빠른 신전 유도.

    단계:
      0~20M steps : scale=0.0 (패널티 없음, 일단 Phase 3 진입 학습)
      20M~40M     : scale=1.0 (느린 팔꿈치 부드럽게 억제)
      40M~60M     : scale=2.0 (중간 강도)
      60M~        : scale=3.0 (빠른 신전 강하게 유도)
    """
    if env.common_step_counter >= num_steps:
        env.p3_elbow_pen_scale = scale
    current = getattr(env, 'p3_elbow_pen_scale', 0.0)
    return torch.tensor(current, device=env.device)


def reward_foot_traction(env) -> torch.Tensor:
    """Phase 2-3: 발바닥 접지력 클수록 보상 (견인력 확보).
    양 발바닥이 지면을 강하게 누를수록 팔 부담이 줄어 뒤로 넘어지지 않음.
    """
    fn    = torch.norm(env.scene.sensors["feet_contact"].data.net_forces_w, dim=-1)
    total = fn[:, 0] + fn[:, 1]
    phase = _phase(env)
    mask  = ((phase == 2) | (phase == 3)).float()
    return torch.clamp(total / 500.0, 0.0, 1.0) * mask


def penalty_arm_overload(env) -> torch.Tensor:
    """Phase 2-3: 팔꿈치·어깨 관절 토크가 과도할 때 패널티 (팔 과부하 방지).
    발 견인력 없이 팔에만 의존하는 자세 억제.
    """
    asset   = env.scene["robot"]
    torques = asset.data.applied_torque
    sp_idx  = [i for i, n in enumerate(asset.joint_names) if "shoulder_pitch" in n]
    ep_idx  = [i for i, n in enumerate(asset.joint_names) if "elbow_pitch"    in n]
    if not sp_idx or not ep_idx:
        return torch.zeros(env.num_envs, device=env.device)
    arm_idx    = sp_idx + ep_idx
    arm_torque = torques[:, arm_idx].abs().mean(dim=1)
    phase      = _phase(env)
    mask       = ((phase == 2) | (phase == 3)).float()
    # 50 Nm 초과분에만 패널티
    excess     = torch.clamp(arm_torque - 50.0, min=0.0)
    return excess * mask


def reward_p2a_ankle_flat(env) -> torch.Tensor:
    """Phase 2: shoulder_pitch < 1.57(90°) 구간에서 발목이 -0.10 근방일 때 보상.
    Phase 2a 구간 — 발바닥 전면 밀착 유지 유도.
    """
    asset   = env.scene["robot"]
    jpos    = asset.data.joint_pos
    phase   = _phase(env)
    sp_idx  = [i for i, n in enumerate(asset.joint_names) if "shoulder_pitch" in n]
    ank_idx = [i for i, n in enumerate(asset.joint_names) if "ankle_pitch"    in n]
    result  = torch.zeros(env.num_envs, device=env.device)
    mask_p2 = (phase == 2)
    if not mask_p2.any() or not sp_idx or not ank_idx:
        return result
    sp  = jpos[mask_p2][:, sp_idx].mean(dim=1)
    ank = jpos[mask_p2][:, ank_idx].mean(dim=1)
    p2a = (sp < 1.75)    # Phase 2a 구간: 어깨 아직 100° 미만
    flat_rew = torch.exp(-torch.square(ank - (-0.10)) * 25.0)   # target -0.10
    tmp = torch.zeros(mask_p2.sum(), device=env.device)
    tmp[p2a] = flat_rew[p2a]
    result[mask_p2] = tmp
    return result


def reward_p2a_elbow_bend(env) -> torch.Tensor:
    """Phase 2: shoulder_pitch < 1.75(100°) 구간에서 팔꿈치가 1.0(57°) 근방일 때 보상.
    Phase 2a 구간 — 팔꿈치 굽힘으로 반동 준비 (신전 시 더 강한 지면 밀기 가능).
    """
    asset   = env.scene["robot"]
    jpos    = asset.data.joint_pos
    phase   = _phase(env)
    sp_idx  = [i for i, n in enumerate(asset.joint_names) if "shoulder_pitch" in n]
    ep_idx  = [i for i, n in enumerate(asset.joint_names) if "elbow_pitch"    in n]
    result  = torch.zeros(env.num_envs, device=env.device)
    mask_p2 = (phase == 2)
    if not mask_p2.any() or not sp_idx or not ep_idx:
        return result
    sp  = jpos[mask_p2][:, sp_idx].mean(dim=1)
    ep  = jpos[mask_p2][:, ep_idx].mean(dim=1)
    p2a = (sp < 1.75)
    bend_rew = torch.exp(-torch.square(ep - 1.00) * 4.0)   # ep=1.0일 때 최대
    tmp = torch.zeros(mask_p2.sum(), device=env.device)
    tmp[p2a] = bend_rew[p2a]
    result[mask_p2] = tmp
    return result


def penalty_arm_backward_late(env) -> torch.Tensor:
    """Phase 4-5에서 팔이 뒤에 남아있는 것 억제.
    v38: 양수=뒤로이므로 Phase 4-5에서 sp>0이면 팔이 뒤에 남은 것 → 패널티.
    """
    asset  = env.scene["robot"]
    jpos   = asset.data.joint_pos
    phase  = _phase(env)
    mask   = (phase >= 4).float()
    sp_idx = [i for i, n in enumerate(asset.joint_names) if "shoulder_pitch" in n]
    if not sp_idx:
        return torch.zeros(env.num_envs, device=env.device)
    sp_mean = jpos[:, sp_idx].mean(dim=1)
    pen = torch.clamp(sp_mean, min=0.0).pow(2)  # v38: sp>0이면 패널티 (Phase4-5에서 뒤로 남은 팔)
    return pen * mask


def penalty_final_pose(env) -> torch.Tensor:
    """Phase 5에서 최종 자세 이탈 패널티."""
    asset  = env.scene["robot"]
    phase  = _phase(env)
    r      = torch.zeros(env.num_envs, device=env.device)
    mask   = phase == 5
    if not mask.any():
        return r
    jpos    = asset.data.joint_pos
    targets = get_target_tensors(env)
    dev     = torch.mean(torch.square(jpos[mask] - targets[5].unsqueeze(0)), dim=1)
    r[mask] = dev
    return r


def penalty_foot_direction(env) -> torch.Tensor:
    """발 방향 교정 패널티 — Phase 2+에서 hip_yaw + ankle_roll → 0 강제."""
    asset  = env.scene["robot"]
    jpos   = asset.data.joint_pos
    phase  = _phase(env)
    mask   = (phase >= 2).float()
    idx    = [i for i, n in enumerate(asset.joint_names)
              if "hip_yaw" in n or "ankle_roll" in n]
    if not idx:
        return torch.zeros(env.num_envs, device=env.device)
    return torch.sum(torch.abs(jpos[:, idx]), dim=1) * mask


def penalty_hip_roll_spread(env) -> torch.Tensor:
    """Phase 1-2: hip_roll 과도 벌어짐 억제 — 다리가 좌우로 너무 벌어지면 팔과 엉킴.
    |hip_roll| > 0.45 이상이면 패널티. Phase 1 목표 0.12, Phase 2 목표 0.12 기준으로
    0.45 이상 벌어지는 것을 강하게 제한.
    """
    asset  = env.scene["robot"]
    jpos   = asset.data.joint_pos
    phase  = _phase(env)
    mask   = (phase <= 2).float()
    hr_idx = [i for i, n in enumerate(asset.joint_names) if "hip_roll" in n]
    if not hr_idx:
        return torch.zeros(env.num_envs, device=env.device)
    hr_abs = torch.abs(jpos[:, hr_idx]).mean(dim=1)
    pen = torch.clamp(hr_abs - 0.45, min=0.0).pow(2)
    return pen * mask


def penalty_feet_distance(env) -> torch.Tensor:
    """양발 간격 초과 패널티 — Phase 1+, max_x=0.20m, max_y=0.35m."""
    asset  = env.scene["robot"]
    phase  = _phase(env)
    mask   = (phase >= 1).float()

    try:
        foot_ids, _ = asset.find_bodies(".*_ankle_roll_link")
        if len(foot_ids) < 2:
            return torch.zeros(env.num_envs, device=env.device)
    except Exception:
        return torch.zeros(env.num_envs, device=env.device)

    left_pos  = asset.data.body_pos_w[:, foot_ids[0], :2]
    right_pos = asset.data.body_pos_w[:, foot_ids[1], :2]
    diff      = left_pos - right_pos

    x_excess = torch.clamp(torch.abs(diff[:, 0]) - 0.20, min=0.0)
    y_excess = torch.clamp(torch.abs(diff[:, 1]) - 0.35, min=0.0)
    return (torch.square(x_excess) + torch.square(y_excess)) * mask


def reward_palm_ground_contact(env) -> torch.Tensor:
    """손바닥 지면 밀착 보상.
    Phase 2: 항상 보상 (팔 뒤로 돌린 채 손바닥 지면 접촉)
    Phase 3: sp > +1.00일 때만 보상 — v42: Phase3에서 어깨는 여전히 뒤로(+1.40), 팔꿈치만 신전
             팔꿈치 신전 = 손바닥이 지면에 고정된 채 상체 밀어 올리기 → 손바닥 접촉 유지 필수
    Phase 4: sp < +0.50 (팔이 앞으로 스윙 중 손가락이 자연히 뜨면 해제)
    Phase 5+: 해제
    """
    asset  = env.scene["robot"]
    jpos   = asset.data.joint_pos
    phase  = _phase(env)
    reward = torch.zeros(env.num_envs, device=env.device)
    hand_ids = _get_hand_ids(env)
    if not hand_ids:
        return reward

    sp_idx = [i for i, n in enumerate(asset.joint_names) if "shoulder_pitch" in n]
    sp_mean = jpos[:, sp_idx].mean(dim=1) if sp_idx else torch.zeros(env.num_envs, device=env.device)

    m2 = (phase == 2)
    m3 = (phase == 3) & (sp_mean > 1.00)  # v42: 팔 아직 뒤로 고정 — 손바닥 접촉 유지
    m4 = (phase == 4) & (sp_mean > 0.50)  # v42: 팔 앞으로 스윙 중 손가락 끌기
    mask = m2 | m3 | m4
    if not mask.any():
        return reward

    hand_z = asset.data.body_pos_w[:, hand_ids, 2].min(dim=1).values
    rew = torch.exp(-torch.clamp(hand_z - 0.04, min=0.0) * 40.0)
    reward[mask] = rew[mask]
    return reward


def penalty_palm_off_ground(env) -> torch.Tensor:
    """손바닥 이탈 패널티.
    Phase 2: 항상 패널티 (팔이 뒤에 있어야 하고 손바닥 지면 접촉 필수)
    Phase 3: sp > +1.00일 때만 패널티 — v42: Phase3 어깨 여전히 뒤로(+1.40), 팔꿈치 신전 중
             손바닥이 지면에서 떠버리면 지렛대 효과 상실 → 강력 패널티 유지
    Phase 4: 해제 (팔이 앞으로 스윙하면 손이 자연히 뜸)
    """
    asset   = env.scene["robot"]
    jpos    = asset.data.joint_pos
    phase   = _phase(env)
    penalty = torch.zeros(env.num_envs, device=env.device)
    hand_ids = _get_hand_ids(env)
    if not hand_ids:
        return penalty

    sp_idx = [i for i, n in enumerate(asset.joint_names) if "shoulder_pitch" in n]
    sp_mean = jpos[:, sp_idx].mean(dim=1) if sp_idx else torch.zeros(env.num_envs, device=env.device)

    m2 = (phase == 2)
    m3 = (phase == 3) & (sp_mean > 1.00)  # v42: 팔 뒤에 있는 동안만 (Phase3 내내 해당)
    mask = m2 | m3
    if not mask.any():
        return penalty

    hand_z = asset.data.body_pos_w[:, hand_ids, 2].min(dim=1).values
    pen = torch.clamp(hand_z - 0.08, min=0.0).pow(2)
    penalty[mask] = pen[mask]
    return penalty


def curriculum_host_scale(env, _env_ids, scale: float, num_steps: int) -> torch.Tensor:
    """HoST 강도 커리큘럼 단계.

    num_steps 이후 host_strength_scale을 scale로 설정.
    scale=1.0: 풀 HoST, scale=0.0: HoST 완전 제거.
    env.common_step_counter 기준 (전체 환경 × 스텝 수).
    """
    if env.common_step_counter >= num_steps:
        env.host_strength_scale = scale
    current = getattr(env, 'host_strength_scale', 0.25)  # v42: 초기값 25%
    return torch.tensor(current, device=env.device)


@configclass
class G1HostCurriculumCfg:
    """HoST 견인력 점진적 감소 커리큘럼.

    v42: 초기값 25%에서 시작 — Phase 1 HoST 완전 제거로 공중부양 방지.
    충분한 동작 학습 후 단계적으로 완전 제거.

    1024 env 기준 step 환산:
      30M steps ≈ 약 2시간 (25% → 12.5%)
      60M steps ≈ 약 4시간 (12.5% → 0%)
     120M steps ≈ 약 8시간 (완전 제거 확인 단계)
    """
    host_stage2 = CurrTerm(
        func=curriculum_host_scale,
        params={"scale": 0.125, "num_steps": 30_000_000},
    )
    host_stage3 = CurrTerm(
        func=curriculum_host_scale,
        params={"scale": 0.00, "num_steps": 60_000_000},
    )
    host_stage4 = CurrTerm(
        func=curriculum_host_scale,
        params={"scale": 0.00, "num_steps": 90_000_000},
    )
    host_stage5 = CurrTerm(
        func=curriculum_host_scale,
        params={"scale": 0.00, "num_steps": 120_000_000},
    )


def termination_getup(env, asset_cfg: SceneEntityCfg) -> torch.Tensor:
    """Phase별 종료 조건."""
    asset  = env.scene[asset_cfg.name]
    height = asset.data.root_pos_w[:, 2]
    gz     = asset.data.projected_gravity_b[:, 2]
    phase  = get_phase(height)

    done = torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)

    m1 = phase == 1
    done[m1] = height[m1] < 0.01

    m2 = phase == 2
    done[m2] = (height[m2] < 0.12) | (gz[m2] > 0.85)

    m3p = phase >= 3
    done[m3p] = (height[m3p] < 0.25) | (gz[m3p] > 0.75)

    q   = asset.data.root_quat_w
    w_, x_, y_, z_ = q[:, 0], q[:, 1], q[:, 2], q[:, 3]
    yaw      = torch.atan2(2.0 * (w_ * z_ + x_ * y_), 1.0 - 2.0 * (y_ * y_ + z_ * z_))
    yaw_flip = (torch.abs(yaw) > (torch.pi / 2.0)) & (phase >= 3)
    done    |= yaw_flip

    return done


@configclass
class G1GetUpRewardsCfg(G1Rewards):
    """기립 태스크 전용 보상."""
    phase_pose:      RewTerm | None = None
    height_progress: RewTerm | None = None
    upright:         RewTerm | None = None
    feet_contact:    RewTerm | None = None
    perfect_stand:   RewTerm | None = None
    com_alignment:   RewTerm | None = None
    knee_extension:  RewTerm | None = None
    flat_feet:       RewTerm | None = None
    arm_push:        RewTerm | None = None
    yaw_penalty:          RewTerm | None = None
    hip_yaw_penalty:      RewTerm | None = None
    roll_penalty:         RewTerm | None = None
    torso_penalty:        RewTerm | None = None
    asymmetry_pen:        RewTerm | None = None
    airborne_pen:         RewTerm | None = None
    z_velocity_pen:       RewTerm | None = None
    early_rising_pen:     RewTerm | None = None
    feet_off_ground_pen:  RewTerm | None = None
    arm_forward_pen:      RewTerm | None = None
    arm_elevation_pen:    RewTerm | None = None
    leg_spread_pen:       RewTerm | None = None
    arm_spread_pen:       RewTerm | None = None
    shoulder_yaw_pen:     RewTerm | None = None
    hip_yaw_extreme_pen:  RewTerm | None = None
    arm_backward_late_pen: RewTerm | None = None
    final_pose_pen:       RewTerm | None = None
    foot_direction_pen:   RewTerm | None = None
    feet_distance_pen:    RewTerm | None = None
    arm_not_used_pen:     RewTerm | None = None  # Phase 2 팔 미사용 강력 패널티
    squat_backward_pen:   RewTerm | None = None  # Phase 4-5 뒤로 기울기 패널티
    shoulder_progress_phase2: RewTerm | None = None  # Phase 2 shoulder_pitch 선형 진행 보상
    palm_ground_contact:  RewTerm | None = None  # Phase 2-4 손바닥 지면 밀착 보상
    palm_off_ground_pen:  RewTerm | None = None  # Phase 2-4 손바닥 이탈 패널티
    elbow_hyperext_pen:   RewTerm | None = None  # Phase 2-3 팔꿈치 과신전 패널티
    hip_roll_spread_pen:  RewTerm | None = None  # Phase 1-2 다리 좌우 과도 벌어짐 패널티
    elbow_roll_pen:       RewTerm | None = None  # Phase 1-4 elbow_roll(전완 비틀기) 강력 차단
    shoulder_fwd_pen:     RewTerm | None = None  # Phase 1-2 shoulder_pitch 앞방향(sp>0) 강력 차단
    elbow_overbend_pen:   RewTerm | None = None  # Phase 2 팔꿈치 과굽힘(ep>1.0) 억제
    ankle_pitch_pos_pen:  RewTerm | None = None  # Phase 1-4 ankle_pitch>0 (발꿈치만 닿기) 최대 차단
    elbow_pitch_p12_pen:  RewTerm | None = None  # Phase 1-2 elbow_pitch 목표 이탈 강력 차단
    upright_70deg_rew:    RewTerm | None = None  # Phase 3 상체 70°+ 기립 보상
    forward_topple_pen:   RewTerm | None = None  # Phase 3 앞 넘어짐 방지 패널티
    p3_slow_elbow_pen:    RewTerm | None = None  # Phase 3 팔꿈치 느린 신전 패널티 (커리큘럼)
    foot_traction_rew:    RewTerm | None = None  # Phase 2-3 발 견인력 보상
    arm_overload_pen:     RewTerm | None = None  # Phase 2-3 팔 과부하 패널티
    p2a_ankle_flat_rew:   RewTerm | None = None  # Phase 2a 발목 flat 보상
    p2a_elbow_bend_rew:   RewTerm | None = None  # Phase 2a 팔꿈치 57° 굽힘 보상

@configclass
class G1HostStandupEnvCfg(G1RoughEnvCfg):
    rewards: G1GetUpRewardsCfg = G1GetUpRewardsCfg()
    def __post_init__(self):
        super().__post_init__()

        self.terminations.base_contact = None  # type: ignore[assignment]

        # Terrain
        self.scene.terrain.terrain_type      = "plane"
        self.scene.terrain.terrain_generator = None
        if hasattr(self.curriculum, "terrain_levels"):
            self.curriculum.terrain_levels = None  # type: ignore[assignment]

        # HoST 견인력 점진적 감소 커리큘럼
        self.curriculum.host_stage2 = CurrTerm(  # type: ignore[attr-defined]
            func=curriculum_host_scale,
            params={"scale": 0.75, "num_steps": 30_000_000},
        )
        self.curriculum.host_stage3 = CurrTerm(  # type: ignore[attr-defined]
            func=curriculum_host_scale,
            params={"scale": 0.50, "num_steps": 60_000_000},
        )
        self.curriculum.host_stage4 = CurrTerm(  # type: ignore[attr-defined]
            func=curriculum_host_scale,
            params={"scale": 0.25, "num_steps": 90_000_000},
        )
        self.curriculum.host_stage5 = CurrTerm(  # type: ignore[attr-defined]
            func=curriculum_host_scale,
            params={"scale": 0.00, "num_steps": 120_000_000},
        )
        if hasattr(self.scene, "height_scanner") and self.scene.height_scanner is not None:
            self.scene.height_scanner = None  # type: ignore[assignment]
        if hasattr(self.observations.policy, "height_scan"):
            self.observations.policy.height_scan = None  # type: ignore[assignment]
        self.scene.terrain.physics_material = sim_utils.RigidBodyMaterialCfg(
            static_friction=1.0, dynamic_friction=1.0, restitution=0.0,
            friction_combine_mode="multiply", restitution_combine_mode="multiply",
        )

        # Sensors
        self.scene.feet_contact = ContactSensorCfg(  # type: ignore[attr-defined]
            prim_path="{ENV_REGEX_NS}/Robot/.*_ankle_roll_link",
            history_length=1,
            track_air_time=False,
        )

        # PhysX GPU 버퍼 (4096 env 장기 학습 시 접촉 폭증 대비 — Bus error 방지)
        self.sim.physx.gpu_max_rigid_contact_count = 2**23  # 2M→8M
        self.sim.physx.gpu_max_rigid_patch_count   = 2**22  # 1M→4M

        # Commands
        self.commands.base_velocity = None  # type: ignore[assignment]
        if hasattr(self.observations.policy, "velocity_commands"):
            self.observations.policy.velocity_commands = None  # type: ignore[assignment]

        # Initial state: 고관절/무릎 완전히 일자로 펴진 채 등 대고 누운 자세 (Phase 0 시작)
        # Phase 0 학습: hip=0, knee=0 → hip=-0.55, knee=1.75 (발이 지면에 닿을 때까지 굽히기)
        self.scene.robot.init_state.pos = (0.0, 0.0, 0.12)
        self.scene.robot.init_state.rot = (0.707, 0.0, -0.707, 0.0)
        self.scene.robot.init_state.joint_pos = {
            ".*_hip_pitch_joint":      0.00,  # 완전히 일자 (Phase 0 시작)
            ".*_knee_joint":           0.00,  # 완전히 일자 (Phase 0 시작)
            ".*_hip_roll_joint":       0.0,
            ".*_hip_yaw_joint":        0.0,
            ".*_ankle_pitch_joint":    0.00,  # 일자 자세 시 발목도 중립
            ".*_ankle_roll_joint":     0.0,
            "torso_joint":             0.0,
            ".*_shoulder_pitch_joint": 0.00,
            ".*_shoulder_roll_joint":  0.15,
            ".*_shoulder_yaw_joint":   0.0,
            ".*_elbow_pitch_joint":    0.20,
            ".*_elbow_roll_joint":     0.0,
            ".*_five_joint": 0.0, ".*_three_joint": 0.0, ".*_six_joint": 0.0,
            "left_one_joint": 0.0, "right_one_joint": 0.0,
            "left_two_joint": 0.0, "right_two_joint": 0.0,
            ".*_zero_joint": 0.0, ".*_four_joint": 0.0,
        }
        self.scene.robot.init_state.joint_vel = {".*": 0.0}

        # Events
        self.events.reset_base.params["pose_range"] = {
            "x": (-0.05, 0.05), "y": (-0.05, 0.05), "yaw": (-0.03, 0.03),
        }
        self.events.reset_base.params["velocity_range"] = {
            "x": (0.0, 0.0), "y": (0.0, 0.0), "z": (0.0, 0.0),
            "roll": (0.0, 0.0), "pitch": (0.0, 0.0), "yaw": (0.0, 0.0),
        }
        self.events.reset_robot_joints = None  # type: ignore[assignment]

        # Actuators
        self.scene.robot.actuators["legs"].stiffness = {
            ".*_hip_pitch_joint": 150.0,
            ".*_hip_roll_joint":  150.0,
            ".*_hip_yaw_joint":   150.0,
            ".*_knee_joint":      150.0,
            "torso_joint":        150.0,
        }
        self.scene.robot.actuators["legs"].damping = {
            ".*_hip_pitch_joint": 12.0,
            ".*_hip_roll_joint":  12.0,
            ".*_hip_yaw_joint":   12.0,
            ".*_knee_joint":      12.0,
            "torso_joint":        12.0,
        }
        if hasattr(self.scene.robot.actuators, "feet"):
            self.scene.robot.actuators["feet"].stiffness = {
                ".*_ankle_pitch_joint": 80.0,
                ".*_ankle_roll_joint":  80.0,
            }
            self.scene.robot.actuators["feet"].damping = {
                ".*_ankle_pitch_joint": 8.0,
                ".*_ankle_roll_joint":  8.0,
            }
        if hasattr(self.scene.robot.actuators, "arms"):
            self.scene.robot.actuators["arms"].stiffness = {
                ".*_shoulder_pitch_joint": 70.0,   # v40: 100→70 팔 회전 속도 완화 (급격한 반동력 방지)
                ".*_shoulder_roll_joint":  100.0,
                ".*_shoulder_yaw_joint":   80.0,
                ".*_elbow_pitch_joint":    100.0,
                ".*_elbow_roll_joint":     120.0,
            }
            self.scene.robot.actuators["arms"].damping = {
                ".*_shoulder_pitch_joint": 12.0,   # v40: 10→12 댐핑 증가 (과속 억제)
                ".*_shoulder_roll_joint":  10.0,
                ".*_shoulder_yaw_joint":   8.0,
                ".*_elbow_pitch_joint":    10.0,
                ".*_elbow_roll_joint":     20.0,
            }

        self.events.base_external_force_torque = None  # type: ignore[assignment]
        self.events.apply_host_assist = EventTerm(  # type: ignore[attr-defined]
            func=apply_getup_assist,
            mode="interval",
            interval_range_s=(0.0, 0.0),
            params={"asset_cfg": SceneEntityCfg("robot", body_names="torso_link")},
        )
        self.events.randomize_joint_positions = g1_standup_env_cfg.StandupEventCfg.get_randomize_joint_positions_event()  # type: ignore[attr-defined]
        self.events.randomize_base_mass       = g1_standup_env_cfg.StandupEventCfg.get_randomize_base_mass_event()        # type: ignore[attr-defined]
        self.events.randomize_friction        = g1_standup_env_cfg.StandupEventCfg.get_randomize_friction_event()         # type: ignore[attr-defined]
        self.events.randomize_joint_param     = g1_standup_env_cfg.StandupEventCfg.get_randomize_joint_param_event()      # type: ignore[attr-defined]

        # Disable locomotion rewards
        _disable = [
            "feet_air_time", "track_lin_vel_xy_exp", "track_ang_vel_z_exp",
            "lin_vel_z_l2", "undesired_contacts",
            "flat_orientation_l2", "base_height_l2",
            "joint_deviation_hip", "joint_deviation_arms",
            "joint_deviation_fingers", "joint_deviation_torso",
            "feet_slide", "termination_penalty",
        ]
        for k in _disable:
            if hasattr(self.rewards, k):
                t = getattr(self.rewards, k)
                if t is not None:
                    t.weight = 0.0

        self.rewards.action_rate_l2.weight = -0.05  # v42: 빠른 동작 억제 강화
        self.rewards.dof_acc_l2.weight     = -2.5e-7
        self.rewards.dof_torques_l2.weight = -5.0e-5  # v12 값 복원
        self.rewards.ang_vel_xy_l2.weight  = -0.3
        self.rewards.dof_pos_limits.weight = 0.0   # v33: 관절 한계 패널티 제거 (shoulder_pitch 회전 차단 해소)

        # Rewards (v12 가중치 기준)
        self.rewards.phase_pose      = RewTerm(func=reward_phase_pose,      weight=35.0)
        self.rewards.height_progress = RewTerm(func=reward_height_progress, weight=40.0)
        self.rewards.upright         = RewTerm(func=reward_upright,         weight=12.0)
        self.rewards.feet_contact    = RewTerm(func=reward_feet_contact,    weight=35.0)  # 강화: 발바닥 접지 필수
        self.rewards.perfect_stand   = RewTerm(func=reward_perfect_stand,   weight=80.0)
        self.rewards.com_alignment   = RewTerm(func=reward_com_over_feet,   weight=60.0)
        self.rewards.knee_extension  = RewTerm(func=reward_knee_extension,  weight=20.0)
        self.rewards.flat_feet       = RewTerm(func=reward_flat_feet,       weight=50.0)   # gradient 폭발 방지 (100→50)
        self.rewards.arm_push        = RewTerm(func=reward_arm_push,        weight=100.0)  # 강화: 팔 사용 핵심 보상 (60→100)

        self.rewards.yaw_penalty     = RewTerm(func=penalty_yaw,     weight=-100.0)
        self.rewards.hip_yaw_penalty = RewTerm(func=penalty_hip_yaw, weight=-40.0)
        self.rewards.roll_penalty    = RewTerm(func=penalty_roll,     weight=-30.0)
        self.rewards.torso_penalty   = RewTerm(func=penalty_torso,   weight=-300.0)

        self.rewards.asymmetry_pen       = RewTerm(func=penalty_asymmetry,       weight=-15.0)
        self.rewards.airborne_pen        = RewTerm(func=penalty_airborne,        weight=-80.0)
        self.rewards.z_velocity_pen      = RewTerm(func=penalty_z_velocity,      weight=-15.0)
        self.rewards.early_rising_pen    = RewTerm(func=penalty_early_rising,    weight=-200.0)
        self.rewards.feet_off_ground_pen = RewTerm(func=penalty_feet_off_ground, weight=-500.0)  # 강화: 전 Phase 동일 강도
        self.rewards.arm_forward_pen     = RewTerm(func=penalty_arm_forward_phase2, weight=-400.0)  # 강화: -0.60 기준
        self.rewards.arm_not_used_pen    = RewTerm(func=penalty_arm_not_used,    weight=-300.0)     # Phase2 팔 미사용 (-600→-300: gradient 폭발 방지)
        self.rewards.arm_elevation_pen   = RewTerm(func=penalty_arm_elevation,   weight=-100.0)
        self.rewards.leg_spread_pen      = RewTerm(func=penalty_leg_spread,      weight=-250.0)
        self.rewards.arm_spread_pen      = RewTerm(func=penalty_arm_spread,      weight=-150.0)
        self.rewards.shoulder_yaw_pen    = RewTerm(func=penalty_shoulder_yaw,    weight=-100.0)
        self.rewards.hip_yaw_extreme_pen  = RewTerm(func=penalty_hip_yaw_extreme,  weight=-200.0)
        self.rewards.arm_backward_late_pen = RewTerm(func=penalty_arm_backward_late, weight=-150.0)
        self.rewards.final_pose_pen       = RewTerm(func=penalty_final_pose,       weight=-200.0)
        self.rewards.foot_direction_pen   = RewTerm(func=penalty_foot_direction,   weight=-200.0)
        self.rewards.feet_distance_pen    = RewTerm(func=penalty_feet_distance,    weight=-250.0)
        self.rewards.squat_backward_pen   = RewTerm(func=penalty_squat_backward_lean, weight=-300.0)  # Phase4-5 뒤로 기울기
        # arm_raise_pen 제거: Phase2 shoulder_roll 목표(0.80)와 직접 충돌 → arm_elevation_pen(0.90)으로 대체
        self.rewards.shoulder_progress_phase2 = RewTerm(func=reward_shoulder_progress_phase2, weight=50.0)   # Phase2 어깨 뒤로 선형 유인
        self.rewards.palm_ground_contact      = RewTerm(func=reward_palm_ground_contact,      weight=80.0)   # Phase2-4 손바닥 지면 밀착 보상
        self.rewards.palm_off_ground_pen      = RewTerm(func=penalty_palm_off_ground,         weight=-350.0) # Phase2-4 손바닥 이탈 패널티
        self.rewards.elbow_hyperext_pen       = RewTerm(func=penalty_elbow_hyperextension,    weight=-800.0) # 전Phase 팔꿈치 역방향 꺾임 차단 (-500→-800)
        self.rewards.hip_roll_spread_pen      = RewTerm(func=penalty_hip_roll_spread,         weight=-300.0) # Phase1-2 다리 좌우 과도 벌어짐 차단
        self.rewards.elbow_roll_pen           = RewTerm(func=penalty_elbow_roll,              weight=-800.0) # Phase1-4 elbow_roll 전완 비틀기 차단 (-400→-800: 팔뚝 회전 완전 차단)
        self.rewards.shoulder_fwd_pen         = RewTerm(func=penalty_shoulder_pitch_forward,  weight=-800.0) # Phase1-2 shoulder_pitch 앞방향 강력 차단
        self.rewards.elbow_overbend_pen       = RewTerm(func=penalty_elbow_overbend,          weight=-300.0) # Phase2 팔꿈치 과굽힘(ep>1.0) 억제
        self.rewards.ankle_pitch_pos_pen      = RewTerm(func=penalty_ankle_pitch_positive,    weight=-200.0) # Phase1-4 ankle_pitch>0 차단
        self.rewards.elbow_pitch_p12_pen      = RewTerm(func=penalty_elbow_pitch_phase12,     weight=-400.0) # Phase1-2 팔꿈치 각도 고정 (목표 이탈 차단)

        # Phase 3 push-off 속도 커리큘럼 보상/패널티
        self.rewards.upright_70deg_rew  = RewTerm(func=reward_upright_70deg,   weight=60.0)   # 상체 70°+ 기립 보상
        self.rewards.forward_topple_pen = RewTerm(func=penalty_forward_topple,  weight=-200.0) # 앞 넘어짐 방지
        self.rewards.p3_slow_elbow_pen  = RewTerm(func=penalty_p3_slow_elbow,   weight=-300.0) # 느린 팔꿈치 신전 억제

        # 견인력 메커니즘: 발 접지력 + 팔 과부하 방지 + Phase 2a 발목 flat
        self.rewards.foot_traction_rew  = RewTerm(func=reward_foot_traction,   weight=80.0)
        self.rewards.arm_overload_pen   = RewTerm(func=penalty_arm_overload,   weight=-150.0)
        self.rewards.p2a_ankle_flat_rew = RewTerm(func=reward_p2a_ankle_flat,  weight=60.0)
        self.rewards.p2a_elbow_bend_rew = RewTerm(func=reward_p2a_elbow_bend,  weight=60.0)

        # Phase 3 팔꿈치 신전 속도 커리큘럼
        # 0~20M: scale=0 (패널티 없음, Phase 3 진입 학습 우선)
        # 20M~40M: scale=1 (부드럽게 빠른 신전 유도)
        # 40M~60M: scale=2 (중간 강도)
        # 60M~   : scale=3 (완전한 빠른 신전 요구)
        self.curriculum.p3_speed_stage1 = CurrTerm(  # type: ignore[attr-defined]
            func=curriculum_p3_elbow_pen,
            params={"scale": 1.0, "num_steps": 20_000_000},
        )
        self.curriculum.p3_speed_stage2 = CurrTerm(  # type: ignore[attr-defined]
            func=curriculum_p3_elbow_pen,
            params={"scale": 2.0, "num_steps": 40_000_000},
        )
        self.curriculum.p3_speed_stage3 = CurrTerm(  # type: ignore[attr-defined]
            func=curriculum_p3_elbow_pen,
            params={"scale": 3.0, "num_steps": 60_000_000},
        )

        # Terminations
        self.terminations.getup = TermTerm(  # type: ignore[attr-defined]
            func=termination_getup,
            params={"asset_cfg": SceneEntityCfg("robot")},
        )
        if hasattr(self.terminations, "base_contact"):
            self.terminations.base_contact = None  # type: ignore[assignment]
        if hasattr(self.terminations, "base_height"):
            self.terminations.base_height  = None  # type: ignore[assignment]


@configclass
class G1HostStandupEnvCfg_PLAY(G1HostStandupEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        self.episode_length_s = 20.0
