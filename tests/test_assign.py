"""물건 배정 테스트: 지갑·휴대폰처럼 비슷한 물건이 같은 박스를 차지하지 않는지."""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from backends import assign_boxes  # noqa: E402

PHONE = [100, 100, 160, 200]
WALLET = [300, 100, 370, 190]


def test_one_box_one_name():
    # 지갑 박스가 '휴대폰' 점수도 높게 나오는 상황 (DINO가 헷갈림)
    boxes = [PHONE, WALLET]
    score = [[0.55, 0.30],    # 휴대폰 박스: phone 0.55, wallet 0.30
             [0.60, 0.50]]    # 지갑 박스: phone 0.60(!), wallet 0.50
    out = assign_boxes(score, boxes, ["cell phone", "wallet"], {}, 0.35)
    # 예전 방식이면 휴대폰=지갑 박스, 지갑=없음. 지금은 둘 다 따로 잡힘
    assert out["cell phone"]["box"] != out["wallet"]["box"]
    assert set(out) == {"cell phone", "wallet"}


def test_sticky_keeps_previous_name():
    boxes = [PHONE, WALLET]
    prev = {"cell phone": {"box": PHONE, "score": 0.6}, "wallet": {"box": WALLET, "score": 0.5}}
    score = [[0.52, 0.30],
             [0.58, 0.50]]
    out = assign_boxes(score, boxes, ["cell phone", "wallet"], prev, 0.35)
    assert out["cell phone"]["box"] == PHONE and out["wallet"]["box"] == WALLET


def test_duplicate_boxes_merged():
    boxes = [PHONE, [102, 101, 161, 199]]
    score = [[0.7, 0.4], [0.65, 0.45]]
    out = assign_boxes(score, boxes, ["cell phone", "wallet"], {}, 0.35)
    assert list(out) == ["cell phone"]   # 같은 물건에 '지갑' 이름을 또 붙이지 않음
