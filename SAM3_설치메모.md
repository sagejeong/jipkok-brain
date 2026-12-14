# 집콕두뇌 실행 방법 (WSL2 + RTX 2080 SUPER 기준)

순서대로만 하면 돼. 막히면 그 단계 에러 메시지를 그대로 복붙해서 보내줘.

---

## 0. 오늘 바로 할 것: SAM 3.1 사용 승인 신청 (승인까지 시간 걸릴 수 있음)

1. huggingface.co 가입 → 로그인
2. https://huggingface.co/facebook/sam3.1 들어가서 정보 입력하고 **접근 신청**
3. https://huggingface.co/facebook/sam3 도 똑같이 신청 (3.1이 안 될 때 예비)
4. 오른쪽 위 프로필 → Settings → Access Tokens → **New token** (Read 권한) → 복사해 두기

---

## 1. GPU 확인 (WSL 터미널)

```bash
nvidia-smi
```
RTX 2080 SUPER가 보이면 OK. 안 보이면 Windows에 NVIDIA 최신 드라이버부터 설치.

---

## 2. 파이썬 환경: 수업 때 쓰던 `ai` 환경 그대로 사용

수업 규칙상 torch 재설치·버전 변경 금지. 새 환경 만들지 말고 기존 것 사용
(Python 3.12, torch 2.14 + CUDA 13.0 → SAM 3 조건 충족).

```bash
conda activate ai
python -c "import torch; print(torch.__version__, torch.cuda.is_available(), torch.cuda.get_device_name(0))"
```

---

## 3. SAM 3 코드 설치 + 로그인 + 3.1 체크포인트 받기

폴더 이름이 `sam3`이면 import가 꼬일 수 있어서(SAM2 때 같은 문제) `sam3_repo`로 받음.
torch를 건드리지 않게 `--no-deps`로 설치하고, 빠진 패키지만 따로 설치.

```bash
cd /home/work/vision_ai
git clone https://github.com/facebookresearch/sam3.git sam3_repo
cd sam3_repo
pip install -e . --no-deps
python -c "import sam3; from sam3.model_builder import build_sam3_image_model; print('ok')"
```
`No module named 'xxx'` 가 나오면 그 패키지만 `pip install xxx` 하고 다시 확인 (torch·torchvision 이름이 나오면 설치하지 말고 멈추기).

로그인 (승인 받은 계정 토큰):
```bash
pip install -U huggingface_hub
hf auth login
hf auth whoami
```

3.1 체크포인트 다운로드 (승인 난 뒤에만 됨, 약 3.5GB):
```bash
cd /home/work/vision_ai/jipkok
hf download facebook/sam3.1 sam3.1_multiplex.pt --local-dir ckpt
```
> 파일 이름이 다르면 huggingface.co/facebook/sam3.1 → Files 탭에서 `.pt` 파일 이름 확인해서 바꿔 넣기.

---

## 4. 집콕두뇌 코드 설치

zip을 풀어서 `/home/work/vision_ai/jipkok` 에 넣고 (`conda activate ai` 상태에서):
```bash
cd /home/work/vision_ai/jipkok
pip install flask pillow numpy   # 대부분 이미 있음
```

---

## 5. 사진 한 장으로 먼저 테스트 (제일 중요)

폰으로 책상 위 컵·숟가락·귤 사진 찍어서 `/home/work/vision_ai/jipkok/test.jpg` 로 넣고:

```bash
python test_sam3.py test.jpg cup spoon orange --checkpoint ckpt/sam3.1_multiplex.pt
```

나오는 것: 1~3회차 처리 시간(ms), GPU 메모리, 찾은 물건 점수, `result_test.jpg` (박스+마스크 그림)

| 이렇게 되면 | 이렇게 하기 |
|---|---|
| 에러에 `dtype`, `Half`, `BFloat16` | 끝에 `--dtype fp32` 붙여서 다시 (bf16은 2080에서 느리니 쓰지 말기) |
| `CUDA out of memory` | `--resolution 672` 붙여서 다시 (그래도 안 되면 `--resolution 512`) |
| "SAM 3.1 체크포인트를 못 읽어서 SAM 3로 바꿉니다" | 괜찮음. SAM 3로 자동 전환된 것 (facebook/sam3 승인 필요) |
| 물건을 못 찾음 | 이름을 바꿔 보기: `orange` → `tangerine`, `cup` → `mug` |
| 처리 시간 2000ms 넘음 | `--resolution 672`로 속도 확인 |

**결과 사진(result_test.jpg)과 터미널 출력은 캡처해 두기 → 발표 PPT에 씀**

---

## 6. 웹캠으로 실행

```bash
python app.py --backend sam3 --checkpoint ckpt/sam3.1_multiplex.pt
# 5단계에서 옵션 붙였으면 똑같이: 예) python app.py --backend sam3 --checkpoint ckpt/sam3.1_multiplex.pt --dtype fp32 --resolution 672
```

Windows 크롬에서 **http://localhost:5002** 접속 → 카메라 허용.
웹캠은 브라우저가 켜기 때문에 WSL에서 웹캠 연결 작업은 필요 없음.

- 아래 **사용할 물건**에서 책상에 올린 물건만 켜기 (3개 추천)
- **순서 기억**: 카드 3초 보여줌 → `?`로 바뀌면 그 순서대로 왼쪽부터 놓기 → 1초 가만히 → 채점
- **빠르게 집기**: "준비하세요" 동안 물건 놓기 → 이름 뜨면 바로 들어 올리기
- 오른쪽 아래 **AI 처리 ms** = 한 장 처리 시간 (발표 때 성능 수치로 씀)
- **보호자 대시보드** 버튼 → 날짜별 정답률·반응 시간 그래프

### 승인 없이 바로: Grounding DINO + SAM 2.1 (박스 + 마스크)
수업 때 받아둔 모델만 써서 승인·다운로드 필요 없음 (기획안 원래 구조)
```bash
python app.py --backend dino_sam2
```
SAM 2.1 체크포인트 위치가 다르면 `--sam2-ckpt 경로` 추가.

### SAM 3가 끝까지 안 돌아갈 때 (예비안)
```bash
pip install transformers
python app.py --backend dino
```
Grounding DINO tiny로 같은 게임이 돌아감 (마스크 없이 박스만). 발표 때는 "SAM 3.1 시도 → 8GB GPU 한계로 DINO로 대체"라고 결과에 쓰면 됨.

### GPU 없이 화면만 확인
```bash
python app.py --backend mock
```

---

## 6-1. 휴대폰 카메라로 하기 (방법 2가지)

### 방법 A. 휴대폰을 PC 웹캠으로 쓰기 (제일 쉬움, 코드 그대로)
휴대폰에 웹캠 앱 설치 → PC에 연결하면 크롬에서 웹캠처럼 잡힘.
- 갤럭시 + Windows 11: Windows 설정 → 블루투스 및 장치 → 모바일 장치 → "연결된 카메라로 사용"
- 또는 앱: Iriun Webcam / DroidCam (휴대폰 + PC 둘 다 설치)
→ 크롬 localhost:5002 에서 **카메라 바꾸기** 버튼으로 휴대폰 카메라 선택

### 방법 B. 휴대폰 브라우저로 바로 접속 (같은 와이파이)
휴대폰 브라우저는 https가 아니면 카메라를 못 켬 → `--https` 옵션으로 실행

1) WSL에서 (처음 한 번):
```bash
pip install cryptography
python app.py --backend sam3 --checkpoint ckpt/sam3.1_multiplex.pt --https
hostname -I        # 첫 번째 숫자 = WSL IP (예: 172.xx.xx.xx)
```
2) Windows **PowerShell 관리자 권한**에서 (WSL IP 넣기):
```powershell
netsh interface portproxy add v4tov4 listenport=5002 listenaddress=0.0.0.0 connectport=5002 connectaddress=<WSL IP>
netsh advfirewall firewall add rule name="jipkok 5002" dir=in action=allow protocol=TCP localport=5002
ipconfig           # Wi-Fi 의 IPv4 주소 = PC IP (예: 192.168.0.12)
```
3) 휴대폰 크롬에서 `https://<PC IP>:5002` → "연결이 비공개로 설정되지 않음" → 고급 → 계속 → 카메라 허용
- 휴대폰은 자동으로 **후면 카메라 + 거울 모드 끔**
- WSL을 껐다 켜면 WSL IP가 바뀔 수 있음 → 2)의 첫 줄을 새 IP로 다시 (기존 규칙 지우기: `netsh interface portproxy delete v4tov4 listenport=5002 listenaddress=0.0.0.0`)
- PC에서는 `https://localhost:5002` 로 접속 (경고 나오면 계속)

### 화면 버튼
- **카메라 바꾸기**: 카메라가 2개 이상일 때만 보임 (전면/후면, 노트북/휴대폰)
- **거울 모드**: 앞에서 나를 비출 땐 켜기, 책상을 위/앞에서 내려다볼 땐 끄기. 순서 기억의 "왼쪽부터"는 화면에 보이는 그대로 기준

---

## 7. 카메라 놓는 법 (인식률 차이 큼)

- 노트북 웹캠을 책상이 보이게 살짝 아래로, 물건이 화면 **아래쪽 절반**에 오게
- 배경은 단색 책상, 조명 밝게
- 물건끼리 10cm 이상 띄우기, 물건이 화면 밖으로 안 나가게
- 빠르게 집기는 물건을 **위로** 들어 올려야 인식이 잘 됨

---

## 8. 시연 영상 녹화 (발표용, 1~2분)

Windows에서 크롬 창 켜 놓고 **Win + Alt + R** (Xbox Game Bar 녹화 시작/정지)
→ `동영상\캡처` 폴더에 저장됨. 또는 OBS.

추천 시나리오 (약 90초)
1. 화면 소개 (5초): 물건 3개에 박스·이름·점수 뜨는 것
2. 순서 기억 1판 정답 (25초)
3. 순서 기억 1판 일부러 틀리기 (20초)
4. 빠르게 집기 2판 (20초): 반응 시간 뜨는 것
5. 보호자 대시보드 (10초)

---

## 9. 발표용으로 챙길 결과 (PPT에 넣을 것)

- `result_test.jpg` + 터미널 출력 캡처 (처리 시간, GPU 메모리)
- 웹 화면 캡처 2장 (순서 기억 정답, 빠르게 집기 성공)
- 대시보드 캡처
- 직접 재 본 숫자: 순서 기억 20판 중 정답 몇 판, 평균 AI 처리 ms
- 시연 영상 파일

이거 보내주면 5장 PPT 바로 만들어 줄게.

---

## 파일 설명

| 파일 | 역할 |
|---|---|
| `app.py` | Flask 서버 (웹 화면, 프레임 받기) |
| `backends.py` | AI 모델: SAM 3.1 / Grounding DINO / 테스트용 |
| `game.py` | 게임 규칙 (순서 판정, 들어 올림 판정, 기록) — AI 아닌 직접 짠 코드 |
| `config.py` | 물건 목록, 판정 기준 숫자 |
| `test_sam3.py` | 사진 한 장 테스트 |
| `templates/`, `static/` | 웹 화면 |
| `tests/test_game.py` | 게임 규칙 자동 테스트 (`python -m pytest tests -q`) |
| `data/records.jsonl` | 훈련 기록 (자동 생성) |
