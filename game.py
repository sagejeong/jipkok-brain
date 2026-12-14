"""집콕두뇌 게임 엔진 (AI가 아닌 규칙 코드).

입력: 한 프레임의 탐지 결과 [{name, box}] + 시각 t(초)
출력: 화면에 보여줄 게임 상태(dict)

미션 1 · 순서 기억  : 순서를 3초 보여주고 → 가리고 → 놓은 순서를 왼쪽부터 읽어 채점
미션 2 · 빠르게 집기 : 물건 이름이 뜨면 그 물건만 들어 올림 → 반응 시간 기록
                       (움직임은 물건 자기 크기 기준으로 판정 → 광각/원거리 카메라에서도 동작,
                        다른 물건을 집으면 오답)
"""
import datetime
import json
import os
import random
from collections import defaultdict

import config as C


def josa(word, a="을", b="를"):
    """받침 있으면 a(을/이), 없으면 b(를/가)."""
    if not word:
        return b
    c = word[-1]
    if "가" <= c <= "힣":
        return a if (ord(c) - 0xAC00) % 28 else b
    return b


class Game:
    def __init__(self, objects, active=None, records_path=C.RECORDS_PATH, rng=None):
        self.objects = objects
        self.ko_map = {o["en"]: o["ko"] for o in objects}
        self.active = list(active or [o["en"] for o in objects[:3]])
        self.records_path = records_path
        self.rng = rng or random.Random()
        self.order_level = C.ORDER_LEVEL_START
        self.order_ok_streak = 0
        self.order_ng_streak = 0
        self.grab_limit = C.GRAB_LIMIT_START
        self.stop()

    # ---------- 공통 ----------
    def ko(self, en):
        return self.ko_map.get(en, en)

    def set_active(self, names):
        names = [n for n in names if n in self.ko_map]
        if names:
            self.active = names
        self.stop()

    def stop(self):
        self.mode = None
        self.phase = "idle"
        self.t_phase = 0.0
        self.result = None
        self.score = {"round": 0, "correct": 0}
        self.target = []
        self._msg = ("미션을 골라 주세요", "")

    def _show_sec(self):
        """외우는 시간: 물건이 많을수록 길게 (어르신도 여유 있게)."""
        return C.SHOW_SEC + C.SHOW_PER_OBJ * len(self.target)

    def _session_over(self):
        """한 번에 ROUNDS_PER_SESSION 문제까지. 다 풀면 끝 화면."""
        if self.score["round"] >= C.ROUNDS_PER_SESSION:
            self.phase = "done"
            return True
        return False

    def skip(self):
        """결과 화면에서 '다음 문제' 누르면 바로 넘어감."""
        if self.phase == "result":
            self.t_phase = -1e9

    def start(self, mode):
        self.stop()
        self._last_t = None
        self.mode = mode
        self.phase = "init"

    def _record(self, row):
        row["ts"] = datetime.datetime.now().isoformat(timespec="seconds")
        row["date"] = row["ts"][:10]
        os.makedirs(os.path.dirname(self.records_path) or ".", exist_ok=True)
        with open(self.records_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    @staticmethod
    def _index(dets, w, h, mirror):
        by = {}
        for d in dets:
            x1, y1, x2, y2 = d["box"]
            cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
            by[d["name"]] = {
                "cx": cx, "cy": cy,
                "dx": (w - cx) if mirror else cx,  # 화면(거울 모드)에서 본 x
                "area": max(1.0, (x2 - x1) * (y2 - y1)),
                "size": max(1.0, x2 - x1, y2 - y1),
            }
        return by

    def update(self, dets, w, h, t, mirror=True):
        by = self._index(dets, w, h, mirror)
        lt = getattr(self, "_last_t", None)
        if lt is not None and lt - 5.0 < t < lt:   # 늦게 도착한 옛 프레임은 판정에 안 씀
            return self.view(lt)                    # (5초 넘게 거꾸로 가면 새로고침한 것 → 받아들임)
        self._last_t = t
        if self.mode == "order":
            self._order(by, t)
        elif self.mode == "grab":
            self._grab(by, h, t)
        return self.view(t)

    # ---------- 미션 1 · 순서 기억 ----------
    def _order_new(self, by, t):
        n = min(self.order_level, len(self.active))
        if n < 2:
            self.phase = "need"
            self._msg = ("물건을 2개 이상 골라 주세요", "")
            return
        current = None
        if all(k in by for k in self.active):
            current = [k for k in sorted(self.active, key=lambda k: by[k]["dx"])]
        for _ in range(20):
            target = self.rng.sample(self.active, n)
            if current is None or [k for k in current if k in target] != target:
                break
        self.target = target
        self.phase = "show"
        self.t_phase = t
        # 문제가 나온 순간의 배치를 기억 → 이 배치 그대로면(아직 안 건드림) 판정하지 않음.
        # 정답 순서는 항상 이 배치와 다르게 뽑으니까, 외우는 동안 미리 정답대로 옮겨 놓아도 정답 처리됨
        self.cand, self.cand_t = None, None
        self.initial = [k for k in current if k in target] if current else None
        self.result = None

    def _order_judge(self, answer, t, timeout=False):
        correct = (answer == self.target) and not timeout
        self.score["round"] += 1
        self.score["correct"] += int(correct)
        self._record({"mission": "order", "level": len(self.target), "target": self.target,
                      "answer": answer, "correct": correct, "timeout": timeout})
        if correct:
            self.order_ok_streak += 1
            self.order_ng_streak = 0
            if self.order_ok_streak >= 2:
                self.order_level = min(self.order_level + 1, C.ORDER_LEVEL_MAX, len(self.active))
                self.order_ok_streak = 0
        else:
            self.order_ng_streak += 1
            self.order_ok_streak = 0
            if self.order_ng_streak >= 2:
                self.order_level = max(C.ORDER_LEVEL_MIN, self.order_level - 1)
                self.order_ng_streak = 0
        self.result = {"correct": correct, "answer": answer, "timeout": timeout}
        self.phase = "result"
        self.t_phase = t

    def _order(self, by, t):
        if self.phase in ("init", "need"):
            self._order_new(by, t)
            return
        if self.phase == "show" and t - self.t_phase >= self._show_sec():
            self.phase, self.t_phase = "place", t
        if self.phase == "place":
            if t - self.t_phase > C.PLACE_TIMEOUT:
                self._order_judge([], t, timeout=True)
                return
            visible = [k for k in self.target if k in by]
            if len(visible) < len(self.target):
                self.cand = None
                self.hold = 0.0
                self.seen = len(visible)
                return
            self.seen = len(visible)
            order = sorted(self.target, key=lambda k: by[k]["dx"])
            if self.initial is not None and order == self.initial:
                # 아직 처음 배치 그대로 → 판정하지 않음 (사용자가 옮기길 기다림)
                self.cand = None
                self.hold = 0.0
                return
            if self.initial is None and t - self.t_phase < C.PLACE_GRACE:
                self.hold = 0.0
                return
            # 순서가 바뀌었거나, 물건이 아직 움직이는 중(손에 들고 있음)이면 처음부터 다시 잰다
            pos = {k: (by[k]["cx"], by[k]["cy"], by[k]["size"]) for k in self.target}
            moving = self.cand is not None and any(
                ((pos[k][0] - self.cand_pos[k][0]) ** 2 + (pos[k][1] - self.cand_pos[k][1]) ** 2) ** 0.5
                > C.STILL_REL * self.cand_pos[k][2] for k in self.target)
            if order != self.cand or moving:
                self.cand, self.cand_t, self.cand_pos = order, t, pos
            self.hold = min(1.0, (t - self.cand_t) / C.HOLD_SEC)
            if t - self.cand_t >= C.HOLD_SEC:
                self._order_judge(order, t)
        elif self.phase == "result" and t - self.t_phase >= C.RESULT_SEC:
            if not self._session_over():
                self._order_new(by, t)

    # ---------- 미션 2 · 빠르게 집기 ----------
    def _grab_new(self, t):
        choices = [k for k in self.active if not self.target or k != self.target[0]] or self.active
        self.target = [self.rng.choice(choices)]
        self.phase, self.t_phase = "ready", t
        self.ready_since, self.base, self.lost_since = None, None, None
        self.base_all, self.wrong_since = {}, None
        self.result = None

    @staticmethod
    def _moved(base, cur, h):
        """물건이 움직였는지 판단할 값들: 자기 크기 대비 이동량, 화면 대비 위로 간 정도, 커진 비율."""
        dist = ((cur["cx"] - base["cx"]) ** 2 + (cur["cy"] - base["cy"]) ** 2) ** 0.5
        return dist / base["size"], (base["cy"] - cur["cy"]) / h, cur["area"] / base["area"]

    def _grab_judge(self, ok, rt, t, how=""):
        self.score["round"] += 1
        self.score["correct"] += int(ok)
        row = {"mission": "grab", "target": self.target[0], "limit": round(self.grab_limit, 2),
               "correct": ok, "rt": round(rt, 3) if ok else None, "how": how}
        if how == "wrong":
            row["picked"] = getattr(self, "wrong_name", None)
        self._record(row)
        prev = getattr(self, "last_rt", None)
        if ok:
            self.last_rt = rt
            self.grab_limit = max(C.GRAB_LIMIT_MIN, self.grab_limit * 0.9)
        else:
            self.grab_limit = min(C.GRAB_LIMIT_MAX, self.grab_limit * 1.1)
        self.result = {"correct": ok, "rt": round(rt, 2) if ok else None, "how": how,
                       "prev_rt": round(prev, 2) if (ok and prev) else None,
                       "picked": self.ko(self.wrong_name) if how == "wrong" else None}
        self.phase, self.t_phase = "result", t

    def _grab(self, by, h, t):
        if self.phase == "init":
            self._grab_new(t)
            return
        k = self.target[0] if self.target else None
        if self.phase == "ready":
            if k in by:
                if self.ready_since is None:
                    self.ready_since = t
                elif t - self.ready_since >= 0.8 and t - self.t_phase >= 1.5:
                    self.base = dict(by[k])
                    self.base_all = {n: dict(by[n]) for n in self.active if n in by and n != k}
                    self.phase, self.t_go, self.lost_since, self.wrong_since = "go", t, None, None
            else:
                self.ready_since = None
        elif self.phase == "go":
            el = t - self.t_go
            if k in by:
                self.lost_since = None
                rel, dy, grow = self._moved(self.base, by[k], h)
                if rel >= C.MOVE_REL or dy >= C.LIFT_RATIO or grow >= C.GROW_RATIO:
                    self._grab_judge(True, el, t, "lift")
                    return
            else:
                if self.lost_since is None:
                    self.lost_since = t
                elif t - self.lost_since >= C.LOST_SEC:
                    self._grab_judge(True, self.lost_since - self.t_go, t, "lost")
                    return
            # 다른 물건을 집었는지 (손에 가려 박스가 흔들리는 건 무시하도록 더 크게, 잠깐 이상 유지돼야 오답)
            wrong = None
            for n, b in self.base_all.items():
                if n in by:
                    rel, dy, grow = self._moved(b, by[n], h)
                    if rel >= C.WRONG_REL or grow >= C.GROW_RATIO:
                        wrong = n
                        break
            if wrong:
                if self.wrong_since is None:
                    self.wrong_since = t
                elif t - self.wrong_since >= C.WRONG_HOLD:
                    self.wrong_name = wrong
                    self._grab_judge(False, el, t, "wrong")
                    return
            else:
                self.wrong_since = None
            if el > self.grab_limit:
                self._grab_judge(False, el, t, "timeout")
        elif self.phase == "result" and t - self.t_phase >= C.RESULT_SEC:
            if not self._session_over():
                self._grab_new(t)

    # ---------- 화면용 상태 ----------
    def view(self, t):
        v = {"mode": self.mode, "phase": self.phase, "score": self.score,
             "targets": [{"en": k, "ko": self.ko(k)} for k in self.target],
             "result": self.result, "title": "", "msg": "", "sub": "",
             "rounds": C.ROUNDS_PER_SESSION}
        if self.phase == "result":   # 결과 화면이 넘어가기까지 남은 시간 (로딩 바)
            v["left"] = round(min(C.RESULT_SEC, max(0.0, C.RESULT_SEC - (t - self.t_phase))), 2)
            v["total"] = C.RESULT_SEC
        if self.phase == "done":
            s = self.score
            v["title"] = "순서 기억하기" if self.mode == "order" else "빠르게 집기"
            v["msg"] = "오늘 훈련 끝!"
            v["sub"] = f"{s['round']}번 중 {s['correct']}번 맞았어요"
            return v
        if self.mode is None:
            v["msg"], v["sub"] = self._msg
            return v
        if self.mode == "order":
            v["title"] = "순서 기억"
            v["level"] = self.order_level
            if self.phase == "need":
                v["msg"] = self._msg[0]
            elif self.phase == "show":
                v["msg"] = "이 순서를 기억하세요"
                v["show_total"] = self._show_sec()
                v["remain"] = min(v["show_total"], max(0.0, v["show_total"] - (t - self.t_phase)))
            elif self.phase == "place":
                v["msg"] = "기억한 순서대로 왼쪽부터 놓아 주세요"
                v["place_total"] = C.PLACE_TIMEOUT
                v["place_left"] = round(min(C.PLACE_TIMEOUT, max(0.0, C.PLACE_TIMEOUT - (t - self.t_phase))), 1)
                seen = getattr(self, "seen", 0)
                v["hold"] = getattr(self, "hold", 0.0)
                if seen < len(self.target):
                    v["sub"] = f"물건 {seen}/{len(self.target)}개 보여요"
                elif v["hold"] > 0:
                    v["sub"] = "그대로 잠깐만요…"
                else:
                    v["sub"] = "물건을 옮겨 주세요"
            elif self.phase == "result":
                r = self.result
                v["msg"] = "정답이에요!" if r["correct"] else ("시간이 다 됐어요" if r["timeout"] else "아쉬워요")
                v["sub"] = "정답: " + " → ".join(self.ko(k) for k in self.target)
        elif self.mode == "grab":
            v["title"] = "빠르게 집기"
            v["limit"] = round(self.grab_limit, 2)
            name = self.ko(self.target[0]) if self.target else ""
            if self.phase == "ready":
                v["msg"] = "준비하세요"
                v["sub"] = "물건들을 화면에 보이게 놓고 손을 떼 주세요"
            elif self.phase == "go":
                v["msg"] = f"{name}!"
                v["sub"] = f"{name}{josa(name)} 들어 올리세요"
                v["elapsed"] = round(t - self.t_go, 2)
            elif self.phase == "result":
                r = self.result
                if r["correct"]:
                    v["msg"] = f"성공! {r['rt']:.2f}초"
                    v["sub"] = f"다음 제한 시간 {self.grab_limit:.1f}초"
                elif r["how"] == "wrong":
                    v["msg"] = "다른 물건이에요"
                    v["sub"] = f"{r['picked']}{josa(r['picked'])} 집었어요. 정답은 {name}"
                else:
                    v["msg"] = "시간 초과"
                    v["sub"] = f"정답은 {name}. 다음 제한 시간 {self.grab_limit:.1f}초"
        return v


def load_stats(path=C.RECORDS_PATH, days=7):
    rows = []
    if os.path.exists(path):
        with open(path, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    try:
                        rows.append(json.loads(line))
                    except json.JSONDecodeError:
                        pass
    by_day = defaultdict(lambda: {"order_total": 0, "order_correct": 0, "grab_total": 0,
                                  "grab_success": 0, "rts": []})
    for r in rows:
        d = by_day[r.get("date", "?")]
        if r.get("mission") == "order":
            d["order_total"] += 1
            d["order_correct"] += int(bool(r.get("correct")))
        elif r.get("mission") == "grab":
            d["grab_total"] += 1
            if r.get("correct"):
                d["grab_success"] += 1
                if r.get("rt") is not None:
                    d["rts"].append(r["rt"])
    out = []
    for date in sorted(by_day)[-days:]:
        d = by_day[date]
        out.append({
            "date": date,
            "order_total": d["order_total"], "order_correct": d["order_correct"],
            "order_acc": round(d["order_correct"] / d["order_total"] * 100) if d["order_total"] else None,
            "grab_total": d["grab_total"], "grab_success": d["grab_success"],
            "grab_avg_rt": round(sum(d["rts"]) / len(d["rts"]), 2) if d["rts"] else None,
        })
    return {"days": out, "recent": rows[-15:][::-1]}
