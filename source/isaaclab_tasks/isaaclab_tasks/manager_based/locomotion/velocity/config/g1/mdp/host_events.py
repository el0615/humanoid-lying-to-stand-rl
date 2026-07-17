import torch
from typing import TYPE_CHECKING
from isaaclab.managers import SceneEntityCfg
from isaaclab.assets import Articulation

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv

def apply_pulling_force_event(env: "ManagerBasedRLEnv", env_ids: torch.Tensor, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")):
    """매 스텝마다 로봇의 Base에 수직 견인력을 가하는 함수"""
    robot: Articulation = env.scene[asset_cfg.name]
    
    # G1 로봇의 루트 링크인 base_link 인덱스 추출
    base_idx = robot.find_bodies("base_link")[0] 

    # 커리큘럼 매니저에서 현재 업데이트된 'vertical_pulling_force' 값을 가져옴
    # get_term_values를 사용하여 현재 스텝의 커리큘럼 값을 참조합니다.
    force_mag = env.curriculum_manager.get_term_values("vertical_pulling_force")
    
    # 해당 환경(env_ids)들에 대해 Z축(하늘 방향)으로 힘 벡터 생성
    # [num_applied_envs, num_bodies_in_asset, 3] 형태가 필요함
    forces = torch.zeros((len(env_ids), robot.num_bodies, 3), device=env.device)
    
    # 선택된 환경의 base_link(인덱스 0번 혹은 추출한 base_idx)에 힘 적용
    # 커리큘럼 값은 scalar이므로 해당 환경 개수만큼 확장하여 적용
    forces[:, 0, 2] = force_mag[env_ids] if isinstance(force_mag, torch.Tensor) else force_mag
    
    # 로봇 몸체에 외력 적용 (torque는 0)
    robot.set_external_force_and_torque(forces, torch.zeros_like(forces), env_ids=env_ids)