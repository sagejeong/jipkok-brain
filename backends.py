"""물건 탐지 백엔드.

- Sam3Backend : SAM 3.1(없으면 SAM 3) — 글자로 물건을 찾고 마스크까지 만듦 (메인)
- DinoBackend : Grounding DINO tiny — 박스만 (SAM 3가 안 돌아갈 때 예비)
- MockBackend : GPU 없이 화면/로직 테스트용 가짜 탐지

모든 백엔드는 detect(image, names) -> [ {name, score, box[x1,y1,x2,y2], mask(H×W bool 또는 None)} ] 를 돌려줌.
물건 이름(name)이 곧 ID라서 프레임마다 같은 물건을 같은 이름으로 알아봄.
"""
import base64
import contextlib
import inspect
import io
import math
import time

import numpy as np
from PIL import Image

PALETTE = [(19, 166, 201), (255, 138, 61), (120, 200, 80), (220, 80, 160),
           (250, 210, 60), (90, 120, 255), (255, 90, 90), (60, 200, 200)]


def _to_np(x):
    if x is None:
        return None
    try:
        import torch
        if isinstance(x, torch.Tensor):
            return x.detach().float().cpu().numpy()
    except ImportError:
        pass
    return np.asarray(x)


def _mask_from(m):
    if m is None:
        return None
    m = _to_np(m)
    m = np.squeeze(m)
    if m.ndim != 2:
        return None
    if m.dtype == bool:
        return m
    return m > (0.5 if m.max() <= 1.0 else 0.0)


class Sam3Backend:
    name = "sam3"

    def __init__(self, checkpoint=None, dtype="fp16", conf=0.4, resolution=None, device="cuda"):
        import torch
        from sam3.model_builder import build_sam3_image_model
        from sam3.model.sam3_image_processor import Sam3Processor

        self.torch = torch
        self.dtype = dtype
        self.conf = conf
        params = inspect.signature(build_sam3_image_model).parameters

        def kw(with_ckpt):
            k = {}
            if "device" in params:
                k["device"] = device
            if with_ckpt and checkpoint:
                if "checkpoint_path" in params:
                    k["checkpoint_path"] = checkpoint
                if "load_from_HF" in params:
                    k["load_from_HF"] = False
            return k

        try:
            self.model = build_sam3_image_model(**kw(True))
            self.version = "SAM 3.1" if checkpoint else "SAM 3"
        except Exception as e:  # 3.1 체크포인트를 이미지 모델이 못 읽는 경우
            if not checkpoint:
                raise
            print("[경고] SAM 3.1 체크포인트를 못 읽어서 SAM 3 기본 체크포인트로 바꿉니다:", e)
            self.model = build_sam3_image_model(**kw(False))
            self.version = "SAM 3 (3.1 로드 실패)"

        pparams = inspect.signature(Sam3Processor.__init__).parameters
        pk = {}
        if "confidence_threshold" in pparams:
            pk["confidence_threshold"] = conf
        if resolution and "resolution" in pparams:
            pk["resolution"] = resolution
        if "device" in pparams:
            pk["device"] = device
        self.proc = Sam3Processor(self.model, **pk)
        print(f"[집콕두뇌] {self.version} 준비 완료 (정밀도 {dtype})")

    def _autocast(self):
        t = self.torch
        if self.dtype == "fp16":
            return t.autocast("cuda", dtype=t.float16)
        if self.dtype == "bf16":
            return t.autocast("cuda", dtype=t.bfloat16)
        return contextlib.nullcontext()

    def _run(self, img, names):
        out = []
        with self.torch.inference_mode(), self._autocast():
            state = self.proc.set_image(img)
            for n in names:
                if hasattr(self.proc, "reset_all_prompts"):
                    try:
                        self.proc.reset_all_prompts(state)
                    except Exception:
                        pass
                o = self.proc.set_text_prompt(state=state, prompt=n)
                scores = _to_np(o.get("scores"))
                boxes = _to_np(o.get("boxes"))
                masks = o.get("masks")
                if scores is None or scores.size == 0:
                    continue
                scores = scores.reshape(-1)
                i = int(scores.argmax())
                if scores[i] < self.conf:
                    continue
                box = boxes.reshape(-1, 4)[i]
                mask = _mask_from(masks[i]) if masks is not None and len(masks) > i else None
                out.append({"name": n, "score": float(scores[i]),
                            "box": [float(v) for v in box], "mask": mask})
        return out

    def detect(self, img, names):
        try:
            return self._run(img, names)
        except RuntimeError as e:
            if self.dtype != "fp32" and ("dtype" in str(e).lower() or "half" in str(e).lower()
                                          or "bfloat" in str(e).lower() or "type" in str(e).lower()):
                print("[경고] 반정밀도 실행 실패 → fp32로 전환:", e)
                self.dtype = "fp32"
                return self._run(img, names)
            raise


class DinoBackend:
    name = "dino"

    def __init__(self, model_id="IDEA-Research/grounding-dino-tiny", box_th=0.35, text_th=0.25, device="cuda",
                 dtype="fp16", size=480):
        import torch
        from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor

        self.torch = torch
        self.device = device if torch.cuda.is_available() else "cpu"
        self.proc = AutoProcessor.from_pretrained(model_id)
        self.model = AutoModelForZeroShotObjectDetection.from_pretrained(model_id).to(self.device).eval()
        self.box_th, self.text_th = box_th, text_th
        self.dtype, self.size = dtype, size   # size: DINO 입력 짧은 변(기본 800 → 480으로 줄여 속도↑)
        self.t = {}                            # 단계별 처리 시간(ms)
        self._shown = False
        self.version = "Grounding DINO tiny"
        print(f"[집콕두뇌] {self.version} 준비 완료 ({self.device})")

    def detect(self, img, names):
        t0 = time.perf_counter()
        text = ". ".join(names) + "."
        inputs = None
        if self.size:
            try:
                inputs = self.proc(images=img, text=text, return_tensors="pt",
                                   size={"shortest_edge": self.size, "longest_edge": int(self.size * 1.67)})
            except Exception as e:
                print("[경고] DINO 입력 크기 변경 실패, 기본 크기 사용:", e)
                self.size = None
        if inputs is None:
            inputs = self.proc(images=img, text=text, return_tensors="pt")
        inputs = inputs.to(self.device)
        if not self._shown:
            self._shown = True
            print(f"[집콕두뇌] DINO 입력 크기 {tuple(inputs['pixel_values'].shape[-2:])}, {self.dtype}")
        outputs = None
        if self.dtype == "fp16" and self.device != "cpu":
            try:
                with self.torch.inference_mode(), self.torch.autocast("cuda", dtype=self.torch.float16):
                    outputs = self.model(**inputs)
            except Exception as e:
                print("[경고] DINO fp16 실패 → fp32로 전환:", e)
                self.dtype = "fp32"
                outputs = None
        if outputs is None:
            with self.torch.inference_mode():
                outputs = self.model(**inputs)
        for k in ("logits", "pred_boxes"):
            v = getattr(outputs, k, None)
            if v is not None and v.dtype != self.torch.float32:
                setattr(outputs, k, v.float())
        try:   # 물건 이름별 점수표를 직접 만들어 "한 박스 = 한 물건"으로 배정 (지갑↔휴대폰 뒤바뀜 방지)
            best = self._assign(outputs, inputs.input_ids, names, img.size)
        except Exception as e:
            if not getattr(self, "_warned", False):
                self._warned = True
                print("[경고] 물건 배정 방식 실패 → 기본 방식 사용:", e)
            best = self._legacy(outputs, inputs, names, img)
        self.t = {"dino": round((time.perf_counter() - t0) * 1000)}
        return list(best.values())

    def _name_tokens(self, input_ids, names):
        """프롬프트 "a. b. c." 안에서 물건 이름마다 해당하는 토큰 위치."""
        ids = input_ids[0].tolist()
        pos, cur = {}, 0
        for n in names:
            sub = self.proc.tokenizer(n, add_special_tokens=False)["input_ids"]
            for i in range(cur, len(ids) - len(sub) + 1):
                if ids[i:i + len(sub)] == sub:
                    pos[n] = list(range(i, i + len(sub)))
                    cur = i + len(sub)
                    break
        return pos

    def _assign(self, outputs, input_ids, names, size):
        W, H = size
        logits = _to_np(outputs.logits)[0]            # (박스 후보 900, 토큰 256)
        prob = 1 / (1 + np.exp(-logits))
        pos = self._name_tokens(input_ids, names)
        if not pos:
            raise RuntimeError("이름 토큰을 못 찾음")
        nm = [n for n in names if n in pos]
        score = np.stack([prob[:, pos[n]].max(1) for n in nm], 1)   # (후보, 물건)
        cb = _to_np(outputs.pred_boxes)[0]            # cx, cy, w, h (0~1)
        boxes = np.stack([(cb[:, 0] - cb[:, 2] / 2) * W, (cb[:, 1] - cb[:, 3] / 2) * H,
                          (cb[:, 0] + cb[:, 2] / 2) * W, (cb[:, 1] + cb[:, 3] / 2) * H], 1)
        self.prev = assign_boxes(score, boxes, nm, getattr(self, "prev", {}), self.box_th)
        return {n: {"name": n, "score": v["score"], "box": v["box"], "mask": None} for n, v in self.prev.items()}

    def _legacy(self, outputs, inputs, names, img):
        size = [img.size[::-1]]
        try:
            res = self.proc.post_process_grounded_object_detection(
                outputs, inputs.input_ids, threshold=self.box_th, text_threshold=self.text_th, target_sizes=size)[0]
        except TypeError:
            res = self.proc.post_process_grounded_object_detection(
                outputs, inputs.input_ids, box_threshold=self.box_th, text_threshold=self.text_th, target_sizes=size)[0]
        labels = res.get("text_labels", res.get("labels"))
        best = {}
        for b, sc, l in zip(res["boxes"], res["scores"], labels):
            l = str(l).lower().strip()
            if not l:
                continue
            n = next(iter([n for n in names if n == l] or sorted([n for n in names if n in l], key=len, reverse=True) or [n for n in names if l in n]), None)
            if n is None:
                continue
            sc = float(sc)
            if n not in best or sc > best[n]["score"]:
                best[n] = {"name": n, "score": sc, "box": [float(v) for v in _to_np(b)], "mask": None}
        return best


def _iou(a, b):
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    u = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / u if u > 0 else 0.0


STICK = 0.15    # 직전 프레임과 같은 자리 박스면 점수 가산 → 이름이 프레임마다 왔다갔다 안 함
SAME_BOX = 0.6  # 이 이상 겹치면 같은 물건으로 봄 (한 물건에 이름 두 개 금지)


def assign_boxes(score, boxes, names, prev, th, top=60, max_boxes=12):
    """score: (후보 수, 물건 수) 이름별 점수, boxes: (후보 수, 4).
    1) 겹치는 후보 박스를 하나로 합치고  2) 점수 합이 가장 큰 '박스 하나 = 물건 하나' 배정을 고름.
    → 지갑 박스가 휴대폰 점수도 조금 높게 나와도, 휴대폰은 휴대폰 박스로, 지갑은 지갑 박스로 감."""
    score = np.asarray(score, dtype=np.float32)
    boxes = np.asarray(boxes, dtype=np.float32)
    order = [int(q) for q in np.argsort(-score.max(1))[:top] if score[q].max() >= th]
    uniq = []                                   # 서로 다른 물체 박스들
    for q in order:
        b = [float(v) for v in boxes[q]]
        hit = next((u for u in uniq if _iou(b, u["box"]) > SAME_BOX), None)
        if hit is None:
            if len(uniq) < max_boxes:
                uniq.append({"box": b, "s": score[q].copy()})
        else:
            hit["s"] = np.maximum(hit["s"], score[q])
    if not uniq:
        return {}
    gain = np.zeros((len(uniq), len(names)), dtype=np.float32)
    for i, u in enumerate(uniq):
        for j, n in enumerate(names):
            s = float(u["s"][j])
            if s >= th:
                gain[i, j] = s + (STICK * _iou(u["box"], prev[n]["box"]) if n in prev else 0.0)
    try:
        from scipy.optimize import linear_sum_assignment
        rows, cols = linear_sum_assignment(-gain)
        pairs = list(zip(rows, cols))
    except ImportError:                         # scipy 없으면 작은 문제라 전부 따져봄
        pairs = _best_pairs(gain)
    out = {}
    for i, j in pairs:
        if gain[i, j] > 0:
            out[names[j]] = {"score": float(uniq[i]["s"][j]), "box": uniq[i]["box"]}
    return out


def _best_pairs(gain):
    import itertools
    import math as _m
    nb, nn = gain.shape
    if _m.perm(max(nb, nn), min(nb, nn)) > 50000:   # 너무 크면 점수 높은 순으로
        pairs, ub, un = [], set(), set()
        for i, j in sorted(np.ndindex(nb, nn), key=lambda p: -gain[p]):
            if i not in ub and j not in un:
                pairs.append((i, j)); ub.add(i); un.add(j)
        return pairs
    best, best_v = [], -1.0
    if nb >= nn:
        for perm in itertools.permutations(range(nb), nn):
            v = sum(gain[perm[j], j] for j in range(nn))
            if v > best_v:
                best_v, best = v, [(perm[j], j) for j in range(nn)]
    else:
        for perm in itertools.permutations(range(nn), nb):
            v = sum(gain[i, perm[i]] for i in range(nb))
            if v > best_v:
                best_v, best = v, [(i, perm[i]) for i in range(nb)]
    return best


class DinoSam2Backend(DinoBackend):
    """Grounding DINO로 박스 → SAM 2.1로 마스크. (기획안 원래 구조, 승인 필요 없음)"""
    name = "dino_sam2"

    def __init__(self, sam2_ckpt, sam2_cfg="configs/sam2.1/sam2.1_hiera_t.yaml", dtype="fp16", **kw):
        super().__init__(dtype=dtype, **kw)
        from sam2.build_sam import build_sam2
        from sam2.sam2_image_predictor import SAM2ImagePredictor

        self.sam2 = SAM2ImagePredictor(build_sam2(sam2_cfg, sam2_ckpt, device=self.device))
        self.version = "Grounding DINO tiny + SAM 2.1 tiny"
        print(f"[집콕두뇌] {self.version} 준비 완료")

    use_sam = True   # app.py가 프레임마다 정함 (SAM_EVERY)

    def detect(self, img, names):
        dets = super().detect(img, names)
        if not dets or not self.use_sam:
            if getattr(self, "_sam_ms", None) is not None:
                self.t["sam"] = self._sam_ms
            return dets
        t = self.torch
        t1 = time.perf_counter()
        ac = t.autocast("cuda", dtype=t.float16) if (self.dtype == "fp16" and self.device != "cpu") \
            else contextlib.nullcontext()
        try:
            with t.inference_mode(), ac:
                self.sam2.set_image(np.array(img))
                boxes = np.array([d["box"] for d in dets], dtype=np.float32)
                masks, _, _ = self.sam2.predict(box=boxes, multimask_output=False)
            masks = np.asarray(masks)
            if masks.ndim == 3:          # 박스 1개일 때 (1,H,W)
                masks = masks[None]
            for d, m in zip(dets, masks):
                d["mask"] = _mask_from(m)
        except Exception as e:  # 마스크가 실패해도 박스로 게임은 계속
            print("[경고] SAM 2.1 마스크 실패, 박스만 사용:", e)
        self.t["sam"] = self._sam_ms = round((time.perf_counter() - t1) * 1000)
        return dets


class MockBackend:
    """GPU 없이 테스트용: 물건을 화면에 일정 간격으로 놓인 것처럼 돌려줌."""
    name = "mock"
    version = "Mock (테스트용)"

    def __init__(self, order=None):
        self.order = order  # 테스트에서 순서를 바꿔 넣을 수 있음

    def detect(self, img, names):
        w, h = img.size
        seq = self.order or names
        out = []
        n = max(len(seq), 1)
        for i, nm in enumerate(seq):
            if nm not in names:
                continue
            cx = w * (i + 1) / (n + 1)
            cy = h * 0.65 + 6 * math.sin(time.time() * 2 + i)
            bw, bh = w * 0.12, h * 0.2
            box = [cx - bw / 2, cy - bh / 2, cx + bw / 2, cy + bh / 2]
            yy, xx = np.ogrid[:h, :w]
            mask = ((xx - cx) / (bw / 2)) ** 2 + ((yy - cy) / (bh / 2)) ** 2 <= 1
            out.append({"name": nm, "score": 0.9, "box": box, "mask": mask})
        return out


def mask_crop_png(det, w, h, max_side=96):
    """물건 하나의 마스크를 박스 크기로 잘라 작은 PNG(흰색+투명도)로. 화면에서 박스를 따라 늘려 그림."""
    m = det.get("mask")
    if m is None:
        return None
    m = np.asarray(m)
    if m.shape != (h, w):
        m = np.array(Image.fromarray(m.astype(np.uint8) * 255).resize((w, h), Image.NEAREST)) > 0
    x1, y1, x2, y2 = det["box"]
    x1, y1 = max(0, int(x1)), max(0, int(y1))
    x2, y2 = min(w, int(round(x2))), min(h, int(round(y2)))
    if x2 - x1 < 2 or y2 - y1 < 2:
        return None
    a = Image.fromarray(m[y1:y2, x1:x2].astype(np.uint8) * 255)
    sc = min(1.0, max_side / max(a.size))
    if sc < 1.0:
        a = a.resize((max(1, round(a.width * sc)), max(1, round(a.height * sc))), Image.BILINEAR)
    im = Image.new("RGBA", a.size, (255, 255, 255, 0))
    im.putalpha(a)
    buf = io.BytesIO()
    im.save(buf, "PNG")
    return base64.b64encode(buf.getvalue()).decode()


def masks_to_png(dets, names, w, h, out_w=320):
    """여러 물건 마스크를 색칠한 반투명 PNG(base64) 한 장으로 합침."""
    if not any(d.get("mask") is not None for d in dets):
        return None
    over = np.zeros((h, w, 4), dtype=np.uint8)
    for d in dets:
        m = d.get("mask")
        if m is None:
            continue
        if m.shape != (h, w):
            m = np.array(Image.fromarray(m.astype(np.uint8) * 255).resize((w, h), Image.NEAREST)) > 0
        c = PALETTE[names.index(d["name"]) % len(PALETTE)] if d["name"] in names else PALETTE[0]
        over[m] = (*c, 120)
    im = Image.fromarray(over, "RGBA")
    if w > out_w:
        im = im.resize((out_w, round(h * out_w / w)), Image.NEAREST)
    buf = io.BytesIO()
    im.save(buf, "PNG")
    return base64.b64encode(buf.getvalue()).decode()


SAM2_CKPT = "/home/work/vision_ai/sam2/checkpoints/sam2.1_hiera_tiny.pt"


def make_backend(kind, checkpoint=None, dtype="fp16", conf=0.4, resolution=None, sam2_ckpt=None, dino_size=480):
    if kind == "sam3":
        return Sam3Backend(checkpoint=checkpoint, dtype=dtype, conf=conf, resolution=resolution)
    if kind == "dino":
        return DinoBackend(dtype=dtype, size=dino_size)
    if kind == "dino_sam2":
        return DinoSam2Backend(sam2_ckpt or SAM2_CKPT, dtype=dtype, size=dino_size)
    if kind == "mock":
        return MockBackend()
    raise ValueError(f"알 수 없는 backend: {kind}")
