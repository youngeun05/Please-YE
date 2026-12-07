"""Driving-condition image corruptions for the 12/7 report experiments (not used by the submitted system).

Every condition is deterministic and, except jpeg, uses only integer/LUT numpy operations or the legacy
numpy RandomState stream, so the Pi (numpy 2.2) and the PC (numpy 2.4) produce byte-identical images.
`python3 corrupt.py --hash <image_dir> <id...>` prints a SHA-256 per condition to check that.
"""
from __future__ import annotations

import hashlib
import sys
import zlib

import numpy as np

CONDITIONS = ["clean", "dark", "bright", "noise", "blur", "fog", "jpeg"]
LABELS = {
    "clean": "원본",
    "dark": "어두움 (노출 30%, 밤·터널)",
    "bright": "눈부심 (노출 180%, 밝은 곳은 포화, 역광)",
    "noise": "센서 노이즈 (가우시안 σ=12)",
    "blur": "흔들림 (가로 9픽셀 모션 블러)",
    "fog": "안개 (밝은 회색 200과 50% 섞음)",
    "jpeg": "압축 (JPEG 품질 20)",
}


def _lut(fn) -> np.ndarray:
    return np.array([min(255, max(0, int(fn(v) + 0.5))) for v in range(256)], dtype=np.uint8)


_LUTS = {
    "dark": _lut(lambda v: v * 0.30),
    "bright": _lut(lambda v: v * 1.80),
    "fog": _lut(lambda v: v * 0.5 + 200 * 0.5),
}


def _seed(cond: str, sample_id: str) -> int:
    return zlib.crc32(f"{cond}:{sample_id}".encode())


def apply(image_bgr: np.ndarray, cond: str, sample_id: str) -> np.ndarray:
    if cond == "clean":
        return image_bgr
    if cond in _LUTS:
        return _LUTS[cond][image_bgr]
    if cond == "noise":
        rng = np.random.RandomState(_seed(cond, sample_id))
        noisy = image_bgr.astype(np.float64) + rng.normal(0.0, 12.0, image_bgr.shape)
        return np.clip(np.rint(noisy), 0, 255).astype(np.uint8)
    if cond == "blur":
        k = 9
        pad = np.pad(image_bgr.astype(np.int32), ((0, 0), (k // 2, k // 2), (0, 0)), mode="edge")
        acc = np.zeros(image_bgr.shape, dtype=np.int32)
        w = image_bgr.shape[1]
        for s in range(k):
            acc += pad[:, s:s + w, :]
        return ((acc + k // 2) // k).astype(np.uint8)
    if cond == "jpeg":
        import cv2
        ok, buf = cv2.imencode(".jpg", image_bgr, [cv2.IMWRITE_JPEG_QUALITY, 20])
        assert ok
        return cv2.imdecode(buf, cv2.IMREAD_COLOR)
    raise ValueError(cond)


if __name__ == "__main__":
    import cv2
    from pathlib import Path
    if len(sys.argv) < 4 or sys.argv[1] != "--hash":
        raise SystemExit("usage: corrupt.py --hash <image_dir> <id> [id...]")
    d = Path(sys.argv[2])
    for sid in sys.argv[3:]:
        img = cv2.imread(str(d / f"{sid}.png"), cv2.IMREAD_COLOR)
        print(sid, " ".join(f"{c}:{hashlib.sha256(apply(img, c, sid).tobytes()).hexdigest()[:12]}" for c in CONDITIONS))
