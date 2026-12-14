# 집콕두뇌

웹캠이 식탁 위 물건을 알아보고, 어르신이 그 물건으로 기억력을 훈련하는 웹 서비스입니다.
2026년 2학기 머신러닝 기말 프로젝트 (한국폴리텍대학 인천캠퍼스 AI융합소프트웨어과).

<!-- 시연 영상: -->


https://github.com/user-attachments/assets/6c943710-11cc-42d4-a51d-e9d3f92e3854



## 무엇을 하나

- **순서 기억**: 화면이 보여준 물건 순서를 외워서 왼쪽부터 놓습니다. 손을 떼고 3초 멈추면 채점합니다.
- **빠르게 집기**: 음성으로 부른 물건을 집습니다. 다른 물건을 집으면 오답입니다.
- **보호자 기록**: `/dashboard`에서 최근 7일 정답률과 반응 시간을 봅니다.

치매 치료가 아니라, 진단 전 단계(경도인지장애)의 예방 훈련을 목표로 합니다.

## 어떻게 동작하나

1. 브라우저가 웹캠 프레임을 서버로 보냅니다.
2. **Grounding DINO tiny**가 물건 이름 텍스트("wallet. pen. book.")로 박스를 찾습니다. 추가 학습 없음.
3. **헝가리안 배정**으로 이름과 박스를 1:1로 묶습니다 (지갑·휴대폰 혼동 해결).
4. **SAM 2.1 tiny**가 박스 안 물체의 윤곽(마스크)을 그립니다. 2프레임마다 실행.
5. **규칙 판정**: 물건 크기 대비 이동량과 시간으로 채점합니다.

RTX 2080 SUPER, fp16 기준 프레임당 약 272 ms (DINO 246 + SAM 89).

| 파일 | 역할 |
| --- | --- |
| `config.py` | 물건 20종, 판정 기준 숫자 |
| `backends.py` | DINO 탐지, 헝가리안 배정, SAM 2.1 마스크 |
| `game.py` | 게임 규칙, 난이도, 기록 저장 |
| `app.py` | Flask 서버, 사용자(탭)별 게임 상태 |
| `static/`, `templates/` | 화면, 음성 안내, 대시보드 |
| `tests/` | pytest 20개 |

## 실행

**Colab (GPU 없어도 됨)**: `jipkok_colab.ipynb`를 Colab에서 열고 런타임을 T4 GPU로 바꾼 뒤 위에서부터 실행합니다. 마지막 셀에 나오는 `https://….trycloudflare.com` 주소로 접속합니다 (폰 카메라 가능).

**내 PC (NVIDIA GPU)**:

```bash
pip install -r requirements.txt
pip install "git+https://github.com/facebookresearch/sam2.git"
mkdir -p ckpt && wget -O ckpt/sam2.1_hiera_tiny.pt https://dl.fbaipublicfiles.com/segment_anything_2/092824/sam2.1_hiera_tiny.pt
python app.py --sam2-ckpt ckpt/sam2.1_hiera_tiny.pt
```

브라우저에서 http://localhost:5002 를 엽니다. GPU 없이 화면만 보려면 `python app.py --backend mock`.

## 한계

- 개발 중 테스트(본인, 26회)만 했고 어르신 대상 검증은 하지 않았습니다.
- 조명·카메라 각도에 따라 인식이 흔들릴 수 있습니다.
- 보호자 기록은 아직 모든 사용자가 한 파일을 같이 씁니다.
