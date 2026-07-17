"""G1 Supine-to-Stand RL 수정 이력 PDF 생성 (fpdf2 + NotoSansCJK)"""

from fpdf import FPDF

FONT_PATH = "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"
FONT_BOLD_PATH = "/usr/share/fonts/opentype/noto/NotoSansCJK-Medium.ttc"
OUTPUT = "/home/robotics/IsaacLab/G1_Standup_RL_수정이력.pdf"

# ── 색상 ─────────────────────────────────────────────────────────────────────
C_NAVY   = (22,  33,  62)
C_BLUE   = (15,  52,  96)
C_ACCENT = (52, 152, 219)
C_GRAY   = (120, 120, 120)
C_LGRAY  = (245, 245, 245)
C_WHITE  = (255, 255, 255)
C_BLACK  = (30,  30,  30)
C_HBG    = (22,  33,  62)   # 테이블 헤더 배경

class PDF(FPDF):
    def __init__(self):
        super().__init__(orientation="P", unit="mm", format="A4")
        self.set_auto_page_break(auto=True, margin=20)
        self.set_margins(22, 20, 22)
        self.add_font("Noto",     "", FONT_PATH)
        self.add_font("NotoBold", "", FONT_BOLD_PATH)

    # ── 헤더/푸터 ─────────────────────────────────────────────────────────
    def header(self):
        if self.page_no() == 1:
            return
        self.set_font("Noto", size=8)
        self.set_text_color(*C_GRAY)
        self.cell(0, 8, "G1 Supine-to-Stand RL 수정 이력 보고서", align="L")
        self.set_x(-22)
        self.cell(0, 8, f"{self.page_no()}", align="R")
        self.ln(2)
        self.set_draw_color(*C_ACCENT)
        self.set_line_width(0.3)
        self.line(self.l_margin, self.get_y(), self.w - self.r_margin, self.get_y())
        self.ln(3)
        self.set_text_color(*C_BLACK)

    def footer(self):
        if self.page_no() == 1:
            return
        self.set_y(-15)
        self.set_font("Noto", size=7)
        self.set_text_color(*C_GRAY)
        self.cell(0, 5, "IsaacLab | RSL-RL PPO | Unitree G1 29-DOF", align="C")

    # ── 편의 메서드 ───────────────────────────────────────────────────────
    def h1(self, text):
        self.ln(4)
        self.set_fill_color(*C_NAVY)
        self.set_text_color(*C_WHITE)
        self.set_font("NotoBold", size=12)
        self.cell(0, 9, f"  {text}", fill=True, ln=True)
        self.set_text_color(*C_BLACK)
        self.ln(2)

    def h2(self, text):
        self.ln(3)
        self.set_font("NotoBold", size=10)
        self.set_text_color(*C_BLUE)
        self.set_draw_color(*C_ACCENT)
        self.set_line_width(0.5)
        x = self.get_x()
        y = self.get_y()
        self.line(x, y + 4, x + 3, y + 4)
        self.set_x(x + 5)
        self.cell(0, 6, text, ln=True)
        self.set_text_color(*C_BLACK)
        self.ln(1)

    def body(self, text, indent=0):
        self.set_font("Noto", size=9)
        self.set_text_color(*C_BLACK)
        if indent:
            self.set_x(self.l_margin + indent)
        self.multi_cell(0, 5.5, text)
        self.ln(1)

    def bullet(self, text):
        self.set_font("Noto", size=9)
        self.set_text_color(*C_BLACK)
        x = self.get_x()
        self.set_x(self.l_margin + 4)
        self.cell(4, 5.5, "•")
        self.set_x(self.l_margin + 8)
        self.multi_cell(0, 5.5, text)

    def code_block(self, lines):
        self.set_fill_color(*C_LGRAY)
        self.set_font("Courier", size=8)
        self.set_text_color(50, 50, 50)
        self.ln(1)
        for line in lines:
            self.set_x(self.l_margin + 4)
            self.cell(0, 5, line, fill=True, ln=True)
        self.set_text_color(*C_BLACK)
        self.ln(2)

    def kv(self, key, val):
        """key: bold, val: normal, inline"""
        self.set_font("NotoBold", size=9)
        self.set_text_color(*C_BLUE)
        self.cell(self.get_string_width(key) + 1, 6, key)
        self.set_font("Noto", size=9)
        self.set_text_color(*C_BLACK)
        self.multi_cell(0, 6, val)

    def table(self, headers, rows, col_widths):
        """Simple table with header row"""
        # header
        self.set_fill_color(*C_HBG)
        self.set_text_color(*C_WHITE)
        self.set_font("NotoBold", size=8)
        for h, w in zip(headers, col_widths):
            self.cell(w, 7, f" {h}", border=1, fill=True)
        self.ln()
        # rows
        self.set_text_color(*C_BLACK)
        self.set_font("Noto", size=8)
        for i, row in enumerate(rows):
            fill = i % 2 == 0
            self.set_fill_color(*C_LGRAY if fill else C_WHITE)
            # compute max lines in this row
            max_lines = 1
            for cell, w in zip(row, col_widths):
                lines = len(str(cell).split("\n"))
                max_lines = max(max_lines, lines)
            row_h = 6 * max_lines
            for cell, w in zip(row, col_widths):
                x, y = self.get_x(), self.get_y()
                self.multi_cell(w, 6, f" {cell}", border=1, fill=fill)
                self.set_xy(x + w, y)
            self.ln(row_h)
        self.ln(2)

    def hr(self):
        self.set_draw_color(*C_ACCENT)
        self.set_line_width(0.3)
        self.line(self.l_margin, self.get_y(), self.w - self.r_margin, self.get_y())
        self.ln(3)


# ════════════════════════════════════════════════════════════════════════════
pdf = PDF()

# ── 표지 ─────────────────────────────────────────────────────────────────────
pdf.add_page()
pdf.set_fill_color(*C_NAVY)
pdf.rect(0, 0, 210, 70, "F")
pdf.ln(18)
pdf.set_font("NotoBold", size=22)
pdf.set_text_color(*C_WHITE)
pdf.cell(0, 12, "G1 Supine-to-Stand", align="C", ln=True)
pdf.set_font("NotoBold", size=15)
pdf.cell(0, 10, "강화학습 보상 설계 수정 이력 보고서", align="C", ln=True)
pdf.ln(4)
pdf.set_font("Noto", size=9)
pdf.set_text_color(180, 200, 230)
pdf.cell(0, 6, "IsaacLab  |  RSL-RL PPO  |  Unitree G1 29-DOF  |  2026년 4월", align="C", ln=True)
pdf.set_text_color(*C_BLACK)
pdf.ln(18)

# ── 1. 과제 개요 ──────────────────────────────────────────────────────────────
pdf.h1("1. 과제 개요")
pdf.body(
    "본 보고서는 Unitree G1 휴머노이드 로봇의 Supine-to-Stand(누운 자세 → 기립) "
    "강화학습 태스크를 개발하는 과정에서 발생한 문제와 이를 해결하기 위해 수행한 "
    "보상 함수 및 학습 설정 변경 이력을 정리한다."
)
pdf.h2("1.1 학습 환경")
pdf.table(
    ["항목", "설명"],
    [
        ["시뮬레이터", "NVIDIA Isaac Sim (IsaacLab Framework)"],
        ["학습 알고리즘", "RSL-RL PPO (Proximal Policy Optimization)"],
        ["로봇", "Unitree G1 29-DOF"],
        ["환경 수", "4,096 병렬 환경"],
        ["태스크 목표", "바닥에 누운 상태에서 자력으로 기립"],
        ["초기 자세", "옆으로 누운 자세 (pelvis z ≈ 0.22m)"],
        ["목표 골반 높이", "0.74m"],
    ],
    [45, 121]
)

# ── 2. 핵심 문제 ──────────────────────────────────────────────────────────────
pdf.h1("2. 핵심 문제: 쪼그려 앉기 Local Optimum")
pdf.body(
    "학습 초기에는 로봇이 정상적으로 기립하는 것처럼 보였으나, 특정 시점 이후 "
    "쪼그려 앉은 자세에 고착(local optimum)되는 현상이 반복적으로 관찰되었다."
)
pdf.h2("2.1 현상")
for t in [
    "로봇이 완전히 기립(0.74m)하지 않고 약 0.55~0.65m 높이에서 정체",
    "무릎이 과도하게 구부러진 쪼그린 자세에서 안정적 equilibrium 형성",
    "넘어지지 않고 에피소드를 유지하므로 에이전트 입장에서는 합리적 선택",
]:
    pdf.bullet(t)
pdf.ln(2)
pdf.h2("2.2 원인 분석")
pdf.body(
    "pelvis_height 보상은 Gaussian 커널(σ=0.15)을 사용했는데, 이 경우 "
    "0.55m 높이에서도 최대 보상의 상당 비율을 수령할 수 있었다. "
    "쪼그린 자세가 넘어질 위험 없이 높은 보상을 얻는 stable equilibrium이 되었다."
)
pdf.table(
    ["높이", "pelvis_height 보상 비율 (σ=0.15, target=0.74m)"],
    [
        ["0.74m (목표)", "100%  (최대)"],
        ["0.68m", "약 87%"],
        ["0.62m", "약 57%"],
        ["0.55m", "약 25%"],
    ],
    [35, 131]
)

# ── 3. 수정 이력 ──────────────────────────────────────────────────────────────
pdf.add_page()
pdf.h1("3. 수정 이력")

# 3.1
pdf.h2("3.1 초기 보상 구조 구축  (2026년 3월 20일 전후)")
pdf.kv("수정 이유: ", "기립 태스크에 필요한 기본 보상 항목 설계")
pdf.table(
    ["보상 항목", "가중치", "역할"],
    [
        ["pelvis_height", "+30", "골반 높이 보상 — 기립의 핵심 동기"],
        ["feet_contact", "+10", "양발 지면 접촉 유지"],
        ["upright", "+10", "상체 직립 유지"],
        ["airborne_penalty", "-30", "발 미접지 억제"],
        ["target_pose_deviation", "-2", "기립 목표 자세와의 편차 패널티"],
        ["foot_direction", "-5", "발 11자 방향 유지 (hip_yaw)"],
        ["feet_slide", "-5", "발 미끄러짐 억제"],
        ["action_rate_l2", "-0.005", "부드러운 동작 유도"],
    ],
    [48, 18, 100]
)

# 3.2
pdf.h2("3.2 pelvis_height 보상 구조 개선 — 선형+가우시안 혼합")
pdf.kv("수정 이유: ", "순수 가우시안만 사용하면 초반(낮은 높이) 구간에서 보상 신호가 거의 없어 학습이 느림")
for t in [
    "blend_height(0.50m) 이하: 선형 보상 → 기립 초반 동기 부여",
    "blend_height 이상: 가우시안 보상 → 목표 근방에 집중",
    "두 구간이 blend_height에서 연속적으로 이어지도록 스케일 맞춤",
]:
    pdf.bullet(t)
pdf.ln(2)
pdf.code_block([
    "gaussian_rew = exp(-(z - 0.74)^2 / (2 * 0.15^2))",
    "linear_rew   = clamp((z - 0.05) / (0.50 - 0.05), 0, 1) * gaussian(0.50)",
    "height_rew   = linear_rew  if z < 0.50",
    "             = gaussian_rew if z >= 0.50",
])

# 3.3
pdf.h2("3.3 sigma 조정 시도 및 원복")
pdf.kv("수정 이유: ", "sigma를 줄여 목표 높이 근방에만 보상을 집중시켜 local optimum 회피 시도")
pdf.table(
    ["시도", "sigma 값", "결과"],
    [
        ["원본", "0.15", "0.55m에서도 상당한 보상 → local optimum 유발"],
        ["1차 변경", "0.08", "보상 신호가 너무 좁아 학습 불안정"],
        ["2차 변경", "0.10", "일부 개선되었으나 근본 해결 안 됨"],
        ["최종 원복", "0.15", "체크포인트 resume을 위해 원복"],
    ],
    [25, 22, 119]
)

# 3.4
pdf.h2("3.4 포즈 패널티 강화 시도 (실패)")
pdf.kv("수정 이유: ", "쪼그린 자세에 강한 패널티를 줘서 기립 유도 시도")
for t in [
    "target_pose_deviation 가중치를 -2에서 더 크게 증가",
    "결과: 에이전트가 기립 자체를 포기하고 처음부터 쓰러지는 현상 발생",
    "기립 보상보다 포즈 패널티가 더 커지면서 역효과 → 원복",
]:
    pdf.bullet(t)
pdf.ln(3)

# 3.5
pdf.h2("3.5 추가 보상 항목 도입")
pdf.kv("수정 이유: ", "기립 자세의 질적 향상 및 안정성을 위한 세부 보상 추가")
pdf.table(
    ["추가 항목", "가중치", "역할"],
    [
        ["foot_orientation", "-10", "발목 roll 방향 수평 유지"],
        ["asymmetry_penalty", "-3", "좌우 관절 대칭 유도"],
        ["body_yaw_penalty", "-3", "몸통 회전(yaw) 억제 → 정면 기립"],
        ["xy_vel_penalty", "-5", "XY 이동 억제 → 제자리 기립"],
        ["torso_tilt_penalty", "-8", "상체 기울기 억제"],
        ["vertical_vel_penalty", "-5", "과도한 수직 속도 억제"],
    ],
    [48, 18, 100]
)

pdf.add_page()

# 3.6
pdf.h2("3.6 낙하 감지 종료 조건 추가 및 제거")
pdf.kv("추가 이유: ", "급격히 낙하할 때 에피소드를 조기 종료해 무의미한 시간 낭비 방지")
pdf.code_block([
    "def terminate_on_fall_impact(env, max_fall_speed=2.0, min_height=0.4):",
    "    pelvis_z = asset.data.root_pos_w[:, 2]",
    "    vz       = asset.data.root_lin_vel_w[:, 2]",
    "    return (pelvis_z > min_height) & (vz < -max_fall_speed)",
])
pdf.kv("제거 이유: ", "체크포인트 resume 시 원본에 없던 종료 조건이 추가되어 value function 붕괴(reward 급락) 발생 → 원복 제거")
pdf.ln(2)

# 3.7
pdf.h2("3.7 체크포인트 Resume 문제 및 원복")
pdf.kv("문제: ", "특정 체크포인트에서 resume 학습 시 reward가 지속적으로 감소하는 현상")
pdf.ln(1)
for t in [
    "체크포인트: 2026-04-07_03-09-21/model_45349.pt",
    "원인 1: terminate_on_fall_impact 종료 조건 추가 (원본에 없음)",
    "원인 2: termination_penalty=-100.0 추가 (원본에 없음)",
    "조치: 두 항목 모두 제거하여 원본 체크포인트 환경과 동일하게 맞춤",
]:
    pdf.bullet(t)
pdf.ln(2)
pdf.table(
    ["항목", "원본 체크포인트", "잘못 추가됨", "원복 후"],
    [
        ["terminate_on_fall_impact", "없음", "추가됨", "제거"],
        ["termination_penalty", "None", "-100.0", "None"],
        ["sigma (pelvis_height)", "0.15", "0.08 → 0.10", "0.15"],
    ],
    [50, 35, 32, 29]
)

# 3.8
pdf.h2("3.8 [현재] 패널티 → 가우시안 보너스 전환  (2026년 4월 9일)")
pdf.kv("수정 이유: ",
    "target_pose_deviation을 패널티(음수)로 설계하면 에이전트가 기립 자체를 포기하는 역효과 발생. "
    "보너스(양수) 방식으로 전환하여 기립 의욕은 유지하면서 자세의 질을 향상."
)
pdf.ln(1)
pdf.table(
    ["항목", "이전 (패널티)", "이후 (보너스)"],
    [
        ["함수명", "penalize_target_pose_deviation", "reward_target_pose"],
        ["방식", "항상 활성, 음수 패널티", "높이 조건부 활성, 양수 보너스"],
        ["가중치", "-2", "+10"],
        ["높이 조건", "없음 (누운 상태에도 패널티)", "0.45m 이하: 비활성\n0.68m 이상: full scale"],
        ["오차 계산", "Sum of squared errors", "MSE → exp(-mse / σ²)"],
        ["sigma", "-", "0.15"],
    ],
    [32, 60, 74]
)
pdf.code_block([
    "def reward_target_pose(env, start_height=0.45, full_height=0.68, sigma=0.15):",
    "    scale       = clamp((pelvis_z - 0.45) / (0.68 - 0.45), 0, 1)",
    "    mse         = mean_squared_error(joint_pos, G1_STAND_TARGET_POSE)",
    "    pose_reward = exp(-mse / sigma^2)",
    "    return pose_reward * scale",
])
pdf.kv("기대 효과: ", "")
for t in [
    "누운 상태에서 패널티가 없으므로 기립 의욕 유지",
    "높이가 낮을 때는 보상 0 → 쓸데없는 자세 추종 방지",
    "0.68m 이상에서만 full scale → 완전 기립 시 자세 품질 보상",
    "가우시안 보너스 특성상 음수가 없어 기립 포기 유도 없음",
]:
    pdf.bullet(t)

# ── 4. 최종 보상 구조 ────────────────────────────────────────────────────────
pdf.add_page()
pdf.h1("4. 최종 보상 구조 (현재 적용)")
pdf.table(
    ["보상 항목", "가중치", "역할", "비고"],
    [
        ["pelvis_height",        "+30",    "골반 높이 보상 (기립 핵심)", "선형+가우시안 혼합, σ=0.15"],
        ["feet_contact",         "+10",    "양발 지면 접촉",            ""],
        ["upright",              "+10",    "상체 직립",                 ""],
        ["target_pose_reward",   "+10",    "기립 자세 추종 보너스",      "높이 게이팅, 가우시안 보너스 (신규)"],
        ["airborne_penalty",     "-30",    "발 미접지 억제",             ""],
        ["feet_slide",           "-5",     "발 미끄러짐 억제",           ""],
        ["foot_direction",       "-5",     "발 11자 방향",              "hip_yaw + ankle_roll"],
        ["foot_orientation",     "-10",    "발목 수평 유지",             ""],
        ["xy_vel_penalty",       "-5",     "XY 이동 억제",              ""],
        ["vertical_vel_penalty", "-5",     "과도한 수직속도 억제",        ""],
        ["body_yaw_penalty",     "-3",     "몸통 yaw 회전 억제",         ""],
        ["torso_tilt_penalty",   "-8",     "상체 기울기 억제",           ""],
        ["action_rate_l2",       "-0.005", "부드러운 동작 유도",          ""],
    ],
    [42, 18, 50, 56]
)

# ── 5. 향후 과제 ──────────────────────────────────────────────────────────────
pdf.h1("5. 향후 과제 및 고려사항")
for t in [
    "target_pose_reward 보너스 방식의 효과 검증 (쪼그리기 local optimum 탈출 여부)",
    "resume 학습 시 value function 재적응 기간 모니터링",
    "Command 기반 포즈 추종 시스템 설계 검토 (커스텀 CommandTerm 구현)",
    "시간 기반 phase command: 누운 → 엎드린 → 쪼그린 → 기립 순서 강제 유도",
    "pelvis_height sigma 파라미터 추가 조정 가능성 탐색",
]:
    pdf.bullet(t)

pdf.output(OUTPUT)
print(f"PDF 생성 완료: {OUTPUT}")
