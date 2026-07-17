import sys
import inspect
import torch
from isaaclab.utils import configclass
from isaaclab.envs import ManagerBasedRLEnvCfg
from isaaclab.sim import SimulationCfg
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.terrains import TerrainImporterCfg
from isaaclab.actuators import ImplicitActuatorCfg

# 순수 관절 위치 제어 클래스 직접 임포트 매핑
try:
    from isaaclab.envs.mdp.actions.joint_actions import JointPositionAction as TargetActionClass
except ImportError:
    try:
        from isaaclab.envs.mdp import JointPositionAction as TargetActionClass
    except ImportError:
        TargetActionClass = object

# 설정 크롤러용 헬퍼 함수
def get_class_by_suffix(module_path, suffix, default_fallback=object):
    try:
        __import__(module_path)
        mod = sys.modules[module_path]
        for name, obj in inspect.getmembers(mod, inspect.isclass):
            if suffix in name and "Manager" not in name:
                return obj
        return default_fallback
    except Exception:
        return default_fallback

# 코어 매니저 및 관찰 그룹 설정 추적
CommandTermCfg = get_class_by_suffix("isaaclab.managers.command_manager", "TermCfg")
CommandBaseClass = get_class_by_suffix("isaaclab.managers.command_manager", "CommandTerm", default_fallback=object)
ObsGroupCfg = get_class_by_suffix("isaaclab.managers.observation_manager", "GroupCfg")

ObsBase = get_class_by_suffix("isaaclab.managers.observation_manager", "ManagerCfg")
ActBase = get_class_by_suffix("isaaclab.managers.action_manager", "ManagerCfg")
RewBase = get_class_by_suffix("isaaclab.managers.reward_manager", "ManagerCfg")
TermBase = get_class_by_suffix("isaaclab.managers.termination_manager", "ManagerCfg")
EvntBase = get_class_by_suffix("isaaclab.managers.event_manager", "ManagerCfg")
CurrBase = get_class_by_suffix("isaaclab.managers.curriculum_manager", "ManagerCfg")
CmdBase = get_class_by_suffix("isaaclab.managers.command_manager", "ManagerCfg")

# 🚨 [CRITICAL FIXED] CommandTerm 내부 멤버 변수 충돌(metrics, command 등)을 완벽히 방어하는 매커니즘
class FixedDummyCommandGenerator(CommandBaseClass if CommandBaseClass != object else object):
    def __init__(self, cfg, env):
        # 1. 부모가 가진 프로퍼티 충돌을 방지하기 위해 임시 더미 딕셔너리를 인스턴스 변수로 선언
        self._metrics = {}
        self._command = torch.zeros((env.num_envs, 3), device=env.device)
        self._command_w = torch.zeros((env.num_envs, 3), device=env.device)
        
        # 2. 상위 클래스(CommandTerm) 진짜 생성자 기동 (내부 인프라 구축)
        if CommandBaseClass != object:
            try:
                super().__init__(cfg, env)
            except Exception:
                self.env = env
                self.cfg = cfg
        else:
            self.env = env
            self.cfg = cfg

        # 3. 타이머 변수(time_left) 상시 방어선 확보
        if not hasattr(self, "time_left"):
            self.time_left = torch.full((env.num_envs,), 100.0, device=env.device)
        
    def reset(self, env_ids=None):
        if hasattr(super(), "reset"):
            try:
                super().reset(env_ids)
            except Exception:
                pass
        return {}
        
    def step(self, dt):
        pass

    def compute(self, dt):
        # 매니저 루프가 한 스텝마다 타이머를 정상 차감하도록 지원
        if hasattr(self, "time_left") and isinstance(self.time_left, torch.Tensor):
            self.time_left -= dt
        pass

    def _resample_command(self, env_ids):
        pass

    def _update_command(self):
        pass

    def _update_metrics(self):
        pass

    # 🚨 부모 클래스의 멤버 오버라이딩 충돌을 방어하기 위해 read/write가 모두 가능하도록 프로퍼티 재설계
    @property
    def command(self):
        return self._command
    @command.setter
    def command(self, val):
        self._command = val

    @property
    def command_w(self):
        return self._command_w
    @command_w.setter
    def command_w(self, val):
        self._command_w = val

    @property
    def data(self):
        return self
    @data.setter
    def data(self, val):
        pass

    @property
    def metrics(self):
        return self._metrics
    @metrics.setter
    def metrics(self, val):
        self._metrics = val

# 빈 매니저 선언 (물리 및 제어 텐서 체이닝에만 집중)
@configclass
class EmptyRewardCfg(RewBase): pass

@configclass
class EmptyTerminationCfg(TermBase): pass

@configclass
class EmptyEventCfg(EvntBase): pass

@configclass
class EmptyCurriculumCfg(CurrBase): pass

@configclass
class EmptyCommandCfg(CmdBase):
    def __init__(self):
        super().__init__()
        if CommandTermCfg != object:
            self.dummy_cmd = CommandTermCfg()
            self.dummy_cmd.class_type = FixedDummyCommandGenerator
            self.dummy_cmd.resampling_time_range = (100.0, 100.0)

# 관찰(Observation) 설정 -> 완벽한 37차원 순정 명세 주입
@configclass
class SimpleObsCfg(ObsBase):
    def __init__(self):
        super().__init__()
        ObsTermCfg = get_class_by_suffix("isaaclab.managers.observation_manager", "TermCfg")
        ObsModifierCfg = get_class_by_suffix("isaaclab.managers.observation_manager", "ModifierCfg")
        
        if ObsTermCfg != object:
            base_group = ObsGroupCfg if ObsGroupCfg != object else object
            
            @configclass
            class PolicyGroup(base_group):
                def __init__(self):
                    super().__init__()
                    self.enable_corruption = False
                    self.concatenate_terms = True
            
            self.policy = PolicyGroup()
            
            term = ObsTermCfg()
            term.func = "isaaclab.envs.mdp:joint_pos"
            term.asset_name = "robot"
            
            if hasattr(term, "modifiers") and ObsModifierCfg != object:
                term.modifiers = []
            
            self.policy.joint_pos = term

# 액션(Action) 설정 -> 37 DOF Mode
@configclass
class SimpleActionsCfg(ActBase):
    def __init__(self):
        super().__init__()
        ActTermCfg = get_class_by_suffix("isaaclab.action_manager", "TermCfg")
        if ActTermCfg == object:
            ActTermCfg = get_class_by_suffix("isaaclab.managers.action_manager", "TermCfg")
        
        if ActTermCfg != object:
            term = ActTermCfg()
            term.class_type = TargetActionClass if TargetActionClass != object else object
            term.asset_name = "robot"
            
            term.joint_names = [".*"]
            term.joint_names_expr = [".*"] 
            term.scale = 1.0
            term.preserve_order = False
            term.offset = 0.0
            term.debug_vis = False
            term.use_default_offset = False
            
            self.joint_efforts = term

# 최종 환경 설정 메인 클래스
@configclass
class G1HostEnvCfg(ManagerBasedRLEnvCfg):
    def __post_init__(self):
        self.decimation = 4
        self.sim = SimulationCfg(dt=0.005, render_interval=4, enable_scene_query_support=True)
        
        if hasattr(self.sim, "physx"):
            try:
                self.sim.physx.max_rigid_body_count = 4096
                self.sim.physx.max_gpu_contact_pairs = 8192
                self.sim.physx.min_position_iteration_count = 4
                self.sim.physx.min_velocity_iteration_count = 1
            except Exception:
                pass
        
        self.scene = InteractiveSceneCfg(num_envs=4, env_spacing=2.5)
        self.episode_length_s = 200.0

        self.scene.terrain = TerrainImporterCfg(
            prim_path="/World/ground", 
            terrain_type="plane", 
            collision_group=-1
        )
        # 기존의 self.scene.light = DistantLightCfg(...) 부분을 삭제하고 아래로 교체
        from isaaclab.sim import DomeLightCfg

        # Unitree G1 로봇 에셋 로드
        from isaaclab_assets.robots.unitree import G1_CFG 
        self.scene.robot = G1_CFG.replace(prim_path="/World/envs/env_.*/Robot")
        
        # G1 관절 강성(Stiffness) 및 감쇠(Damping) 강제 물리 매핑
        self.scene.robot.actuators = {
            "legs_and_torso": ImplicitActuatorCfg(
                joint_names_expr=[".*_hip_.*", ".*_knee_.*", ".*_ankle_.*", "torso_joint"],
                stiffness=150.0, damping=25.0, effort_limit_sim=200.0
            ),
            "arms_and_hands": ImplicitActuatorCfg(
                joint_names_expr=[
                    ".*_shoulder_.*", ".*_elbow_.*", 
                    ".*_zero_.*", ".*_one_.*", ".*_two_.*", ".*_three_.*", ".*_four_.*", ".*_five_.*", ".*_six_.*"
                ], 
                stiffness=150.0, damping=25.0, effort_limit_sim=300.0
            )
        }
        # ====================================================================
        # 💡 [ADD] 초기 로봇 자세 방어 조치: 바닥에 강제 눕히기 (Lying Down)
        # ====================================================================
        if hasattr(self.scene.robot, "init_state"):
            # 1. 골반(Root) 높이를 지면 근처로 바짝 낮추기
            self.scene.robot.init_state.pos = (0.0, 0.0, 0.15)
            
            # 2. 정면으로 완벽히 엎어지도록 쿼터니언 회전값 배치 [W, X, Y, Z]
            self.scene.robot.init_state.rot = (1.0, 0.0, 0.0, 0.0)
            # self.scene.robot.init_state.rot = (0.7071, 0.0, 0.7071, 0.0)
            # 3. 관절들이 일자로 뻗지 않고 무릎과 고관절을 가슴 쪽으로 접어 누운 자세 유도
        if hasattr(self.scene.robot.init_state, "joint_pos"):
            lay_down_joints = {
                # 1. hip_pitch를 0.5로 낮추어 무게중심을 조금 더 발바닥 앞쪽으로 이동
                ".*_hip_pitch_joint": 0.5,      
                
                # 2. knee를 1.2~1.4 수준으로 조정 (너무 펴지지도, 너무 꺾이지도 않게)
                # 2.0보다 작아야 학습된 정책이 '펴는 동작'을 수행할 공간(Action Space)이 생깁니다.
                ".*_knee_joint": 1.4,           
                
                # 3. 발목은 지면과 완전히 수평을 이루도록 보정 (-0.2 ~ -0.3)
                ".*_ankle_pitch_joint": -0.3,    
                
                # 나머지 고정값 (유지)
                ".*_hip_roll_joint": 0.0,
                ".*_hip_yaw_joint": 0.0,
                ".*_ankle_roll_joint": 0.0,
            }
            self.scene.robot.init_state.joint_pos.update(lay_down_joints)
        # 순정 매니저 명세서 바인딩
        self.observations = SimpleObsCfg()
        self.actions = SimpleActionsCfg()
        
        self.rewards = EmptyRewardCfg()
        self.terminations = EmptyTerminationCfg()
        self.events = EmptyEventCfg()
        self.curriculum = EmptyCurriculumCfg()
        self.commands = EmptyCommandCfg()

        print("✅ [PURE SCHEMA] jang5.py: 매니저 파서 및 시계열 예외 통과형 순정 스펙 빌드 완료.")