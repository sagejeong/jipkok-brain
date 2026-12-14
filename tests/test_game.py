"""게임 로직 테스트 (GPU 없이). 실행: python -m pytest tests -q"""
import os
import random
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config as C  # noqa: E402
from game import Game, josa, load_stats  # noqa: E402

W, H = 640, 360
C.RESULT_SEC = 2.5          # 테스트는 예전 타이밍 기준
C.SHOW_PER_OBJ = 0.0        # 외우는 시간도 예전처럼 3초
C.HOLD_SEC = 1.0            # 확정 대기도 예전처럼 1초
C.ROUNDS_PER_SESSION = 99   # 여러 판 이어서 테스트


def det(name, x, y=250, size=60):
    return {"name": name, "box": [x - size / 2, y - size / 2, x + size / 2, y + size / 2], "score": 0.9}


def layout(names_left_to_right_on_screen, y=250):
    # 거울 모드: 화면 왼쪽 = 원본 이미지 오른쪽
    n = len(names_left_to_right_on_screen)
    return [det(nm, W - W * (i + 1) / (n + 1), y) for i, nm in enumerate(names_left_to_right_on_screen)]


def new_game(tmp):
    return Game(C.OBJECTS, ["cup", "spoon", "orange"], records_path=os.path.join(tmp, "r.jsonl"), rng=random.Random(1))


def run(g, dets, t0, t1, step=0.3):
    t = t0
    v = None
    while t <= t1 + 1e-9:
        v = g.update(dets, W, H, t)
        t = round(t + step, 3)
    return v, t


def test_josa():
    assert josa("컵") == "을" and josa("숟가락") == "을" and josa("바나나") == "를"
    assert josa("귤", "이", "가") == "이" and josa("리모컨", "이", "가") == "이" and josa("가위", "이", "가") == "가"


def test_order_correct_flow():
    with tempfile.TemporaryDirectory() as tmp:
        g = new_game(tmp)
        start = ["cup", "spoon", "orange"]
        g.start("order")
        v = g.update(layout(start), W, H, 0.0)
        assert v["phase"] == "show"
        target = [x["en"] for x in v["targets"]]
        assert target != start, "정답 순서가 지금 배치와 같으면 안 됨"
        # 보여주는 동안
        v, t = run(g, layout(start), 0.3, 3.2)
        assert v["phase"] == "place"
        # 아직 처음 배치 그대로면 판정 안 함
        v, t = run(g, layout(start), t, t + 3)
        assert v["phase"] == "place"
        # 정답대로 옮기고 1초 유지
        v, t = run(g, layout(target), t, t + 1.3)
        assert v["phase"] == "result" and v["result"]["correct"] is True
        assert g.score == {"round": 1, "correct": 1}


def test_order_wrong_and_missing():
    with tempfile.TemporaryDirectory() as tmp:
        g = new_game(tmp)
        start = ["cup", "spoon", "orange"]
        g.start("order")
        v = g.update(layout(start), W, H, 0.0)
        target = [x["en"] for x in v["targets"]]
        v, t = run(g, layout(start), 0.3, 3.3)
        # 하나가 안 보이면 판정 안 함
        v, t = run(g, layout(target)[:2], t, t + 2)
        assert v["phase"] == "place" and "2/3" in v["sub"]
        wrong = [p for p in [["orange", "spoon", "cup"], ["spoon", "cup", "orange"], ["cup", "orange", "spoon"]]
                 if p != target and p != start][0]
        v, t = run(g, layout(wrong), t, t + 1.3)
        assert v["phase"] == "result" and v["result"]["correct"] is False


def test_order_hand_moving_not_judged():
    """손으로 옮기는 중(0.3초마다 배치가 바뀜)에는 판정하지 않아야 함."""
    with tempfile.TemporaryDirectory() as tmp:
        g = new_game(tmp)
        start = ["cup", "spoon", "orange"]
        g.start("order")
        v = g.update(layout(start), W, H, 0.0)
        target = [x["en"] for x in v["targets"]]
        v, t = run(g, layout(start), 0.3, 3.3)
        perms = [["spoon", "cup", "orange"], ["orange", "spoon", "cup"], ["cup", "orange", "spoon"]]
        perms = [p for p in perms if p != start]
        for i in range(8):
            v = g.update(layout(perms[i % 2]), W, H, t)
            t += 0.3
        assert v["phase"] == "place"


def test_order_level_up():
    with tempfile.TemporaryDirectory() as tmp:
        g = Game(C.OBJECTS, ["cup", "spoon", "orange", "banana"], records_path=os.path.join(tmp, "r.jsonl"),
                 rng=random.Random(3))
        g.order_level = 3
        g.start("order")
        t = 0.0
        objs = ["cup", "spoon", "orange", "banana"]
        for rnd in range(2):
            v = g.update(layout(objs), W, H, t)
            target = [x["en"] for x in v["targets"]]
            v, t = run(g, layout(objs), t + 0.3, t + 3.3)
            others = [o for o in objs if o not in target]
            v, t = run(g, layout(target + others), t, t + 1.3)
            assert v["result"]["correct"], v
            v, t = run(g, layout(target + others), t, t + 2.7)
            objs = target + others
        assert g.order_level == 4


def test_grab_success_and_timeout():
    with tempfile.TemporaryDirectory() as tmp:
        g = new_game(tmp)
        g.start("grab")
        base = layout(["cup", "spoon", "orange"])
        v = g.update(base, W, H, 0.0)
        tgt = v["targets"][0]["en"]
        v, t = run(g, base, 0.3, 2.0)
        assert v["phase"] == "go"
        # 1.2초 뒤 들어 올림 (y가 위로 60px = 화면의 16%)
        v, t = run(g, base, t, t + 1.0)
        lifted = [det(d["name"], (d["box"][0] + d["box"][2]) / 2, 190 if d["name"] == tgt else 250) for d in base]
        v = g.update(lifted, W, H, t)
        assert v["phase"] == "result" and v["result"]["correct"] and 1.0 <= v["result"]["rt"] <= 2.2
        assert g.grab_limit < C.GRAB_LIMIT_START
        # 다음 라운드: 안 들면 시간 초과
        v, t = run(g, base, t + 0.3, t + 3.0)
        assert v["phase"] in ("ready", "go")
        v, t = run(g, base, t, t + 8)
        assert g.score["round"] == 2 and g.score["correct"] == 1


def test_grab_lost_counts_as_lift():
    with tempfile.TemporaryDirectory() as tmp:
        g = new_game(tmp)
        g.start("grab")
        base = layout(["cup", "spoon", "orange"])
        v = g.update(base, W, H, 0.0)
        tgt = v["targets"][0]["en"]
        v, t = run(g, base, 0.3, 2.0)
        assert v["phase"] == "go"
        gone = [d for d in base if d["name"] != tgt]
        v, t = run(g, gone, t + 0.5, t + 1.6)
        assert v["phase"] == "result" and v["result"]["correct"] and v["result"]["how"] == "lost"


def test_stats():
    with tempfile.TemporaryDirectory() as tmp:
        g = new_game(tmp)
        g._record({"mission": "order", "correct": True, "target": ["cup"]})
        g._record({"mission": "order", "correct": False, "target": ["cup"]})
        g._record({"mission": "grab", "correct": True, "rt": 1.5, "target": "cup"})
        s = load_stats(g.records_path)
        d = s["days"][-1]
        assert d["order_acc"] == 50 and d["grab_avg_rt"] == 1.5 and len(s["recent"]) == 3


def _to_go(g):
    base = layout(["cup", "spoon", "orange"])
    v = g.update(base, W, H, 0.0)
    tgt = v["targets"][0]["en"]
    v, t = run(g, base, 0.3, 2.0)
    assert v["phase"] == "go"
    return base, tgt, t


def test_grab_small_object_far_camera():
    # 광각: 물건이 작게(20px) 보여서 화면 기준 10%만큼은 안 올라가도, 자기 크기만큼 움직이면 성공
    with tempfile.TemporaryDirectory() as tmp:
        g = new_game(tmp)
        g.start("grab")
        base = [det(d["name"], (d["box"][0] + d["box"][2]) / 2, 250, 20) for d in layout(["cup", "spoon", "orange"])]
        v = g.update(base, W, H, 0.0)
        tgt = v["targets"][0]["en"]
        v, t = run(g, base, 0.3, 2.0)
        assert v["phase"] == "go"
        moved = [det(d["name"], (d["box"][0] + d["box"][2]) / 2, 230 if d["name"] == tgt else 250, 20) for d in base]
        v = g.update(moved, W, H, t + 0.5)   # 20px 위로 = 화면의 5.6%, 자기 크기의 1배
        assert v["phase"] == "result" and v["result"]["correct"]


def test_grab_wrong_object():
    with tempfile.TemporaryDirectory() as tmp:
        g = new_game(tmp)
        g.start("grab")
        base, tgt, t = _to_go(g)
        other = next(d["name"] for d in base if d["name"] != tgt)
        moved = [det(d["name"], (d["box"][0] + d["box"][2]) / 2, 150 if d["name"] == other else 250) for d in base]
        v = g.update(moved, W, H, t + 0.3)
        assert v["phase"] == "go"          # 잠깐은 봐줌
        v = g.update(moved, W, H, t + 0.8)
        assert v["phase"] == "result" and not v["result"]["correct"] and v["result"]["how"] == "wrong"
        assert v["result"]["picked"] == g.ko(other)


def test_grab_hand_occlusion_not_wrong():
    # 손이 지나가며 다른 물건 박스가 잠깐 흔들리는 정도는 오답 아님
    with tempfile.TemporaryDirectory() as tmp:
        g = new_game(tmp)
        g.start("grab")
        base, tgt, t = _to_go(g)
        other = next(d["name"] for d in base if d["name"] != tgt)
        jit = [det(d["name"], (d["box"][0] + d["box"][2]) / 2 + (20 if d["name"] == other else 0), 250) for d in base]
        v, t = run(g, jit, t + 0.3, t + 1.5)
        assert v["phase"] == "go"


def test_old_frame_ignored():
    with tempfile.TemporaryDirectory() as tmp:
        g = new_game(tmp)
        g.start("grab")
        base, tgt, t = _to_go(g)
        v = g.update([], W, H, 0.1)        # 늦게 도착한 옛 프레임
        assert v["phase"] == "go"


def test_page_reload_time_reset():
    with tempfile.TemporaryDirectory() as tmp:
        g = new_game(tmp)
        g.update([], W, H, 500.0)
        g.start("grab")
        v = g.update(layout(["cup", "spoon", "orange"]), W, H, 1.0)   # 새로고침: 시간이 0부터 다시
        assert v["phase"] == "ready"


def test_session_ends_and_skip():
    with tempfile.TemporaryDirectory() as tmp:
        g = new_game(tmp)
        old = C.ROUNDS_PER_SESSION
        C.ROUNDS_PER_SESSION = 1
        try:
            g.start("grab")
            base, tgt, t = _to_go(g)
            v, t = run(g, base, t, t + 8)          # 시간 초과 → 결과
            assert v["phase"] in ("result", "done")
            g.skip()
            v = g.update(base, W, H, t + 0.1)
            assert v["phase"] == "done" and "1번 중 0번" in v["sub"]
        finally:
            C.ROUNDS_PER_SESSION = old


def test_order_not_judged_while_object_in_hand():
    """마지막 물건을 손에 들고 움직이는 동안은 판정하지 않음. 내려놓고 멈추면 그때 판정."""
    with tempfile.TemporaryDirectory() as tmp:
        g = new_game(tmp)
        g.start("order")
        objs = ["cup", "spoon", "orange"]
        v = g.update(layout(objs), W, H, 0.0)
        target = [x["en"] for x in v["targets"]]
        v, t = run(g, [], 0.3, 3.3)                       # 외우는 동안 (판정 없음)
        assert v["phase"] == "place"
        good = layout(target)
        last_name = target[-1]
        # 앞 두 개는 놓았고, 마지막 물건은 손에 들고 이리저리 움직이는 중 (3초 동안)
        for i in range(12):
            dets = [d if d["name"] != last_name else det(last_name, 100 + 25 * (i % 4), 200 + 15 * (i % 3)) for d in good]
            v = g.update(dets, W, H, t)
            t = round(t + 0.25, 3)
            assert v["phase"] == "place", "들고 있는 중에 판정되면 안 됨"
        v, t = run(g, good, t, t + 1.6)                    # 내려놓고 가만히
        assert v["phase"] == "result" and v["result"]["correct"]


def test_order_arranged_during_show_counts():
    """외우는 화면에서 바로 정답대로 옮겨 놓아도, 놓기 화면에서 정답 처리돼야 함 (예전엔 시간 초과)."""
    with tempfile.TemporaryDirectory() as tmp:
        g = new_game(tmp)
        g.start("order")
        objs = ["cup", "spoon", "orange"]
        v = g.update(layout(objs), W, H, 0.0)
        target = [x["en"] for x in v["targets"]]
        assert v["phase"] == "show"
        v, t = run(g, layout(target), 0.3, 3.3)          # 외우는 동안 이미 정답대로 옮김
        assert v["phase"] == "place"
        v, t = run(g, layout(target), t, t + 3.0)        # 그대로 두면 (grace 1.5초 + 확정 1초)
        assert g.score == {"round": 1, "correct": 1}


def test_order_untouched_not_judged():
    """문제 나온 뒤 아무것도 안 건드리면 판정하지 않음 (시간 초과까지 대기)."""
    with tempfile.TemporaryDirectory() as tmp:
        g = new_game(tmp)
        g.start("order")
        objs = ["cup", "spoon", "orange"]
        g.update(layout(objs), W, H, 0.0)
        v, t = run(g, layout(objs), 0.3, 10.0)
        assert v["phase"] == "place"
