import os
import sys

# 1. 경로 추가를 최상단으로 올림
isaac_sim_path = "/home/robotics/.local/share/ov/pkg/isaac-sim-5.0.0"
# Isaac Sim 5.0에서는 아래 경로들이 주로 필요합니다.
sys.path.append(os.path.join(isaac_sim_path, "exts/omni.isaac.kit"))
sys.path.append(os.path.join(isaac_sim_path, "exts/omni.isaac.urdf"))
sys.path.append(os.path.join(isaac_sim_path, "exts/omni.isaac.core"))

# 2. 그 다음 SimulationApp 실행
from omni.isaac.kit import SimulationApp
simulation_app = SimulationApp({"headless": False})

# 3. 앱 실행 후 나머지 모듈 import
import asyncio
import omni.kit.commands
from omni.isaac.urdf import _urdf

# import omni.kit.commands
# from omni.isaac.urdf import _urdf

async def convert_urdf_to_usd(urdf_path, usd_path):
    # URDF 가져오기 설정
    import_config = _urdf.ImportConfig()
    import_config.merge_fixed_joints = False
    import_config.fix_base = True
    import_config.make_default_prim = True
    import_config.create_physics_scene = True
    import_config.save_mesh_asset_outside_maglev = False
    
    # URDF 확장 인터페이스 가져오기
    urdf_interface = _urdf.acquire_urdf_interface()
    
    # 변환 실행
    print(f"변환 시작: {urdf_path}")
    status = await urdf_interface.convert_urdf(
        urdf_path,
        usd_path,
        import_config
    )
    
    if status:
        print(f"변환 성공! 저장 위치: {usd_path}")
    else:
        print("변환 실패.")

# 경로 설정
input_urdf = os.path.abspath("./g1_23dof.urdf")
output_usd = os.path.abspath("./g1_23dof.usd")

# 비동기 루프 실행
asyncio.run(convert_urdf_to_usd(input_urdf, output_usd))

# 앱 종료
simulation_app.close()