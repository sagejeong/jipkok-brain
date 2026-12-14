"""1단계 확인용: 사진 한 장으로 SAM 3(.1)가 물건을 찾는지 테스트.

사용법)
  python test_sam3.py 사진.jpg cup spoon orange
  python test_sam3.py 사진.jpg cup --checkpoint ckpt/sam3.1_multiplex.pt --dtype fp32

결과: result_test.jpg (박스 + 마스크 그려진 사진), 터미널에 점수/처리 시간 출력
"""
import argparse
import time

import numpy as np
from PIL import Image, ImageDraw

from backends import PALETTE, Sam3Backend


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("image")
    ap.add_argument("names", nargs="+")
    ap.add_argument("--checkpoint", default=None)
    ap.add_argument("--dtype", default="fp16", choices=["fp16", "bf16", "fp32"])
    ap.add_argument("--resolution", type=int, default=None)
    a = ap.parse_args()

    import torch
    print("CUDA 사용 가능:", torch.cuda.is_available(), "|", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "")
    be = Sam3Backend(checkpoint=a.checkpoint, dtype=a.dtype, conf=0.3, resolution=a.resolution)
    img = Image.open(a.image).convert("RGB")
    if img.width > 640:
        img = img.resize((640, round(img.height * 640 / img.width)))

    for i in range(3):
        t0 = time.perf_counter()
        dets = be.detect(img, a.names)
        print(f"[{i + 1}회차] {(time.perf_counter() - t0) * 1000:.0f} ms")
    if torch.cuda.is_available():
        print(f"GPU 메모리 최대 사용량: {torch.cuda.max_memory_allocated() / 1024**3:.2f} GB")

    out = np.array(img).copy()
    for d in dets:
        if d["mask"] is not None:
            c = np.array(PALETTE[a.names.index(d["name"]) % len(PALETTE)])
            m = d["mask"]
            if m.shape != out.shape[:2]:
                m = np.array(Image.fromarray(m.astype(np.uint8) * 255).resize(img.size)) > 0
            out[m] = (out[m] * 0.5 + c * 0.5).astype(np.uint8)
    im = Image.fromarray(out)
    dr = ImageDraw.Draw(im)
    for d in dets:
        dr.rectangle(d["box"], outline=PALETTE[a.names.index(d["name"]) % len(PALETTE)], width=3)
        dr.text((d["box"][0] + 4, d["box"][1] + 4), f'{d["name"]} {d["score"]:.2f}', fill="white")
        print(f'  찾음: {d["name"]:<15} 점수 {d["score"]:.2f}  박스 {[round(v) for v in d["box"]]}')
    missing = [n for n in a.names if n not in [d["name"] for d in dets]]
    if missing:
        print("  못 찾음:", missing)
    im.save("result_test.jpg")
    print("→ result_test.jpg 저장")


if __name__ == "__main__":
    main()
