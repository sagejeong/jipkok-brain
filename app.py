"""집콕두뇌 서버.

실행 예)
  python app.py                                  # 기본: Grounding DINO + SAM 2.1 (승인 불필요)
  python app.py --backend sam3                   # SAM 3 (Hugging Face 승인 필요)
  python app.py --backend sam3 --checkpoint ckpt/sam3.1_multiplex.pt   # SAM 3.1
  python app.py --backend dino                   # 예비: Grounding DINO (박스만)
  python app.py --backend dino_sam2              # Grounding DINO + SAM 2.1 tiny (박스 + 마스크, 승인 불필요)
  python app.py --backend mock                   # GPU 없이 화면 테스트

브라우저에서 http://localhost:5002 접속.
웹캠은 브라우저가 직접 켜고, 프레임만 서버로 보냄 → WSL2에서도 웹캠 연결 문제 없음.
"""
import argparse
import io
import threading
import time

from flask import Flask, jsonify, render_template, request
from PIL import Image

import config as C
from backends import make_backend, mask_crop_png
from game import Game, load_stats

app = Flask(__name__)
LOCK = threading.Lock()
STATE = {"backend": None}   # AI 모델은 모든 사용자가 같이 씀 (GPU 메모리 한 벌)
SESS = {}                    # 사용자(브라우저 탭)별 게임 상태: 탭마다 X-Sid 번호를 보냄
SESS_TTL = 30 * 60           # 30분 동안 프레임이 없으면 그 사용자 상태를 지움
SESS_MAX = 20


def new_sess():
    return {"game": Game(C.OBJECTS, C.DEFAULT_ACTIVE), "ms": [], "n": 0, "mcache": {},
            "need_sam": True, "poff": 0.0, "pause_at": None, "prev": {}, "seen": time.monotonic()}


def sess():
    """요청을 보낸 탭의 게임 상태. 번호가 없으면(예전 화면) 'default' 하나를 같이 씀."""
    sid = (request.headers.get("X-Sid") or "default")[:64]
    now = time.monotonic()
    with LOCK:
        for k in [k for k, v in SESS.items() if now - v["seen"] > SESS_TTL]:
            del SESS[k]
        s = SESS.get(sid)
        if s is None:
            if len(SESS) >= SESS_MAX:   # 너무 많으면 가장 오래 안 쓴 사용자부터 정리
                del SESS[min(SESS, key=lambda k: SESS[k]["seen"])]
            s = SESS[sid] = new_sess()
        s["seen"] = now
    return s


def game_clock(s):
    """게임 시계는 서버 시간 기준 (새로고침해도 초가 꼬이지 않게).
    일시정지한 시간만큼은 빼서, 멈춘 동안 제한 시간이 줄지 않음."""
    now = time.monotonic()
    if s["pause_at"] is not None:
        now = s["pause_at"]
    return now - s["poff"]


@app.get("/")
def index():
    return render_template("index.html")


@app.get("/dashboard")
def dashboard():
    return render_template("dashboard.html")


@app.get("/api/config")
def api_config():
    g = sess()["game"]
    b = STATE["backend"]
    return jsonify({"objects": C.OBJECTS, "active": g.active,
                    "model": getattr(b, "version", b.name), "hold": C.HOLD_SEC})


@app.post("/api/active")
def api_active():
    names = (request.get_json(silent=True) or {}).get("active", [])
    g = sess()["game"]
    with LOCK:
        g.set_active(names)
    return jsonify({"active": g.active})


@app.post("/api/start")
def api_start():
    mode = (request.get_json(silent=True) or {}).get("mode")
    g = sess()["game"]
    with LOCK:
        if mode in ("order", "grab"):
            g.start(mode)
        else:
            g.stop()
    return jsonify({"ok": True})


@app.post("/api/pause")
def api_pause():
    on = bool((request.get_json(silent=True) or {}).get("on"))
    s = sess()
    with LOCK:
        if on and s["pause_at"] is None:
            s["pause_at"] = time.monotonic()
        elif not on and s["pause_at"] is not None:
            s["poff"] += time.monotonic() - s["pause_at"]
            s["pause_at"] = None
    return jsonify({"paused": s["pause_at"] is not None})


@app.post("/api/next")
def api_next():
    g = sess()["game"]
    with LOCK:
        g.skip()
    return jsonify({"ok": True})


@app.post("/api/frame")
def api_frame():
    f = request.files.get("frame")
    if f is None:
        return jsonify({"error": "no frame"}), 400
    mirror = request.form.get("mirror", "1") == "1"
    img = Image.open(io.BytesIO(f.read())).convert("RGB")
    w, h = img.size
    s = sess()
    g = s["game"]
    with LOCK:   # GPU는 하나라서 프레임은 한 번에 하나씩 처리
        names = list(g.active)
        be = STATE["backend"]
        s["n"] += 1
        if hasattr(be, "use_sam"):   # SAM은 SAM_EVERY 프레임마다, 새 물건이 보이면 바로
            be.use_sam = s["need_sam"] or s["n"] % max(1, C.SAM_EVERY) == 0
        be.prev = s["prev"]          # 직전 프레임 배정도 사용자별로 (다른 사람 화면과 안 섞이게)
        t0 = time.perf_counter()
        dets = be.detect(img, names)
        ms = (time.perf_counter() - t0) * 1000
        s["prev"] = getattr(be, "prev", {})
        t = game_clock(s)
        game_view = g.update(dets, w, h, t, mirror)
        cache = s["mcache"]
        for d in dets:
            png = mask_crop_png(d, w, h)
            if png:
                cache[d["name"]] = png
        for k in list(cache):
            if k not in names:
                del cache[k]
        s["need_sam"] = any(d["name"] not in cache for d in dets)
        masks = {d["name"]: cache.get(d["name"]) for d in dets}
        s["ms"] = (s["ms"] + [ms])[-20:]
    return jsonify({
        "w": w, "h": h,
        "dets": [{"name": d["name"], "ko": g.ko(d["name"]), "score": round(d["score"], 3),
                  "box": [round(v, 1) for v in d["box"]], "m": masks[d["name"]]} for d in dets],
        "detail": getattr(STATE["backend"], "t", {}),
        "ms": round(ms), "ms_avg": round(sum(s["ms"]) / len(s["ms"])),
        "game": game_view,
    })


@app.get("/api/stats")
def api_stats():
    return jsonify(load_stats(C.RECORDS_PATH))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--backend", default="dino_sam2", choices=["sam3", "dino", "dino_sam2", "mock"])
    ap.add_argument("--checkpoint", default=None, help="SAM 3.1 체크포인트 경로 (sam3.1_multiplex.pt)")
    ap.add_argument("--dtype", default="fp16", choices=["fp16", "bf16", "fp32"])
    ap.add_argument("--resolution", type=int, default=None, help="SAM 3 입력 해상도 (기본 1008, 느리면 672 등)")
    ap.add_argument("--sam2-ckpt", default=None, help="SAM 2.1 체크포인트 (기본: 수업 실습 폴더의 tiny)")
    ap.add_argument("--dino-size", type=int, default=480, help="DINO 입력 크기 (작을수록 빠름, 0=원래 800)")
    ap.add_argument("--port", type=int, default=5002)
    ap.add_argument("--https", action="store_true", help="휴대폰 브라우저 카메라용 (자체 서명 인증서)")
    a = ap.parse_args()

    STATE["backend"] = make_backend(a.backend, checkpoint=a.checkpoint, dtype=a.dtype,
                                    conf=C.CONF_THRESHOLD, resolution=a.resolution, sam2_ckpt=a.sam2_ckpt,
                                    dino_size=a.dino_size or None)
    scheme = "https" if a.https else "http"
    print(f"\n  집콕두뇌 실행 중 →  {scheme}://localhost:{a.port}\n  보호자 대시보드 →  {scheme}://localhost:{a.port}/dashboard\n")
    if a.https:
        print("  휴대폰: 같은 와이파이에서 https://<PC IP>:%d 접속 → '안전하지 않음' 경고에서 계속 진행\n" % a.port)
    app.run(host="0.0.0.0", port=a.port, threaded=True, ssl_context="adhoc" if a.https else None)


if __name__ == "__main__":
    main()
