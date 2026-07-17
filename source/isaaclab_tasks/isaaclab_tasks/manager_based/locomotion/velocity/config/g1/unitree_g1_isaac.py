from isaacsim import SimulationApp

simulation_app = SimulationApp({"headless": False})

from omni.isaac.core import World
from omni.isaac.core.robots import Robot
import numpy as np
import time

# ---------------------------------------------------
# 월드 생성
# ---------------------------------------------------
world = World(stage_units_in_meters=1.0)

# ---------------------------------------------------
# 로봇 로드
# ---------------------------------------------------
robot = world.scene.add(
    Robot(
        prim_path="/World/G1",
        name="g1_robot",
        usd_path="g123dof.usd"
    )
)

world.reset()

# ---------------------------------------------------
# Keyframe 정의
# (MuJoCo key_qpos 값을 그대로 넣으면 됨)
# ---------------------------------------------------

PHASE_POSES = {
    0: np.array([
        # phase0_situp joint values
    ]),

    1: np.array([
        # phase1_stand joint values
    ]),

    2: np.array([
        # phase2_squat joint values
    ])
}

current_phase = -1

start_time = time.time()

# ---------------------------------------------------
# 시뮬레이션 루프
# ---------------------------------------------------
while simulation_app.is_running():

    world.step(render=True)

    elapsed = (time.time() - start_time) % 9

    if elapsed < 3:
        phase = 0

    elif elapsed < 6:
        phase = 1

    else:
        phase = 2

    # phase 변경 시
    if phase != current_phase:

        current_phase = phase

        print(f"Apply Phase : {phase}")

        joint_positions = PHASE_POSES[phase]

        robot.set_joint_positions(joint_positions)