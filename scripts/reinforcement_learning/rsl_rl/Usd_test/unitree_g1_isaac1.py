import os
import sys
import numpy as np
import time

# 1. 경로 강제 주입 (메모리 부족 시 경로 인식 실패 방지)
ISAAC_PATH = "/home/robotics/miniconda3/envs/env_isaaclab/lib/python3.11/site-packages/isaacsim"
for folder in ["exts", "extscache", "extsDeprecated"]:
    p = os.path.join(ISAAC_PATH, folder)
    if os.path.exists(p) and p not in sys.path:
        sys.path.append(p)

# 2. App 초기화 (가장 중요한 설정)
from isaaclab.app import AppLauncher
import argparse

parser = argparse.ArgumentParser()
parser.add_argument("--headless", action="store_true", default=True)
args_cli = parser.parse_args()

# [중요] VRAM 8GB를 위한 최소 사양 설정
app_launcher = AppLauncher(args_cli, custom_config={
    "headless": True,
    "renderer": "Null",              # 렌더러 자체를 끔 (VRAM 대폭 절약)
    "physics_gpu": 0,                # 물리 연산만 GPU 사용
    "enable_ros": False,
    "enable_ros2": False,
    "exts": {"omni.kit.renderer.core": {"present_mode": 0}}
})
simulation_app = app_launcher.app

# 3. 지연 임포트 (App이 안정화된 후 실행)
from omni.isaac.core.utils.extensions import enable_extension
enable_extension("omni.isaac.core")
enable_extension("isaacsim.asset.importer.urdf")

import isaacsim.asset.importer.urdf._urdf as urdf_utils
from isaacsim.core.api.world import World
from isaacsim.core.prims import SingleArticulation as Articulation

# 4. World 및 로봇 생성
world = World(stage_units_in_meters=1.0)
current_dir = os.path.dirname(os.path.abspath(__file__))
urdf_file = "g1_23dof.urdf"

interface = urdf_utils.acquire_urdf_interface()
config = urdf_utils.ImportConfig()
config.fix_base = False

try:
    print(f"[INFO] Initializing World with minimal memory...")
    robot_obj = interface.parse_urdf(current_dir, urdf_file, config)
    stage_path = interface.import_robot(current_dir, urdf_file, robot_obj, config, "/World/G1")
    
    robot = Articulation(stage_path)
    world.scene.add(robot)
    world.reset()
    robot.initialize()
    print(f"[SUCCESS] G1 Spawned in Headless/Null-Renderer mode.")

except Exception as e:
    print(f"[FATAL] Memory or Parse Error: {e}")
    simulation_app.close()
    sys.exit()

# 5. 제어 루프 (동일)
start_time = time.time()
while simulation_app.is_running():
    world.step(render=False) # 렌더링 안 함
    if (time.time() - start_time) > 10.0: break # 테스트용 10초 후 종료

simulation_app.close()