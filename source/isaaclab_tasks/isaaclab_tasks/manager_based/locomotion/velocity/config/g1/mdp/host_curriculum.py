import torch
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv

def update_pulling_force_curriculum(env: "ManagerBasedRLEnv", env_ids: torch.Tensor):
    """학습 진행도에 따라 견인력을 200N에서 0N으로 서서히 줄임"""
    # 최대 반복 횟수 설정 (1000~1500 사이 권장)
    max_iter = 1500.0
    
    # RSL-RL 업데이트 주기(n_steps)인 24를 사용하여 현재 Iteration 계산
    # common_step_counter는 전체 환경의 누적 스텝입니다.
    current_iter = env.common_step_counter / 24.0
    
    # 선형 감소 공식: (1 - 진행률) * 시작값
    alpha = max(0.0, 1.0 - (current_iter / max_iter))
    new_force = 200.0 * alpha
    
    # 이 반환값은 curriculum_manager 내의 'vertical_pulling_force' 값으로 업데이트됩니다.
    return new_force