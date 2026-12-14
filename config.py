# 집콕두뇌 설정 파일
# 집에 있는 물건에 맞게 OBJECTS를 바꿔 쓰면 됩니다.
# en = AI에게 줄 영어 이름(텍스트 프롬프트), ko = 화면에 보일 한국어 이름

OBJECTS = [
    # 부엌
    {"en": "cup", "ko": "컵"},
    {"en": "bowl", "ko": "그릇"},
    {"en": "spoon", "ko": "숟가락"},
    # 과일
    {"en": "orange", "ko": "귤"},
    {"en": "apple", "ko": "사과"},
    {"en": "banana", "ko": "바나나"},
    # 늘 챙기는 물건
    {"en": "glasses", "ko": "안경"},
    {"en": "key", "ko": "열쇠"},
    {"en": "wallet", "ko": "지갑"},
    {"en": "wristwatch", "ko": "손목시계"},
    {"en": "cell phone", "ko": "휴대폰"},
    {"en": "remote control", "ko": "리모컨"},
    {"en": "pill bottle", "ko": "약통"},
    # 욕실
    {"en": "toothbrush", "ko": "칫솔"},
    {"en": "comb", "ko": "빗"},
    {"en": "towel", "ko": "수건"},
    # 기타
    {"en": "scissors", "ko": "가위"},
    {"en": "pen", "ko": "볼펜"},
    {"en": "book", "ko": "책"},
    {"en": "tissue box", "ko": "휴지 상자"},
]

# 처음 켰을 때 쓸 물건 (위 목록의 en 값)
DEFAULT_ACTIVE = ["cup", "spoon", "orange"]

# AI 판정 기준
CONF_THRESHOLD = 0.40   # 이 점수보다 낮으면 못 찾은 것으로 봄
HOLD_SEC = 3.0          # 물건이 모두 보이고 이 시간 동안 안 움직여야 확정 (들고 옮기는 중엔 판정 안 함)
STILL_REL = 0.15        # 물건이 자기 크기의 15% 넘게 움직이면 '아직 옮기는 중'으로 봄
SHOW_SEC = 3.0          # 순서 기억: 정답 순서를 보여주는 기본 시간
SHOW_PER_OBJ = 2.0      # 물건 하나당 추가 시간 → 3개면 3 + 6 = 9초, 5개면 13초
RESULT_SEC = 3.5        # 결과 화면 보여주고 자동으로 다음 문제로 넘어가는 시간
ROUNDS_PER_SESSION = 5  # 한 번에 푸는 문제 수
PLACE_TIMEOUT = 60.0    # 순서 기억: 놓기 제한 시간 (화면에 남은 시간 표시)
PLACE_GRACE = 1.5       # 놓기 시작 후 이 시간 동안은 판정 안 함

# 빠르게 집기
GRAB_LIMIT_START = 5.0  # 처음 제한 시간(초)
GRAB_LIMIT_MIN = 2.0
GRAB_LIMIT_MAX = 10.0
LIFT_RATIO = 0.10       # 중심점이 화면 높이의 10% 이상 위로 가면 "들어 올림"
GROW_RATIO = 1.6        # 박스 넓이가 1.6배 커져도 "들어 올림"(카메라 쪽으로 들어 올린 경우)
LOST_SEC = 0.7          # 물건이 0.7초 이상 사라져도 "들어 올림"으로 봄
MOVE_REL = 0.8          # 물건이 자기 크기의 0.8배 이상 움직이면 "집음" (광각·원거리에서도 동작)
WRONG_REL = 1.0         # 다른 물건이 자기 크기의 1배 이상 움직이면 "다른 물건 집음"
WRONG_HOLD = 0.4        # 그 상태가 0.4초 이상 이어져야 오답 (손에 잠깐 가려 흔들리는 것 무시)

# 속도: SAM 마스크를 몇 프레임마다 새로 딸지 (그 사이엔 이전 마스크를 박스에 맞춰 재사용)
SAM_EVERY = 2

# 순서 기억 난이도
ORDER_LEVEL_START = 3
ORDER_LEVEL_MIN = 2
ORDER_LEVEL_MAX = 5

RECORDS_PATH = "data/records.jsonl"
