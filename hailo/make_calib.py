"""Hailo DFC 보정(calibration) 이미지 묶음 만들기.

splits/calibration.txt 의 KITTI training 이미지(1024장)를 실행 때와 똑같이
letterbox -> RGB uint8 (384, 1248, 3) 로 만들어 .npy 하나 (N, 384, 1248, 3) 로 저장한다.
- 전처리는 bench/kitti_pipeline.to_uint8_nhwc 그대로 (HailoBackend 가 HEF 에 넣는 것과 같은 배열).
- 정규화(/255)는 HEF 안(.alls normalization)에서 하므로 여기서는 하지 않는다.
- internal_val / eval_val 이미지와 겹치지 않는지 확인한다 (평가 이미지로 보정하면 정확도가 부풀려진다).

    .venv/Scripts/python.exe -I hailo/make_calib.py --kitti D:/datasets/KITTI --out D:/hailo_work/calib_1024.npy

같은 전처리로 에뮬레이터 정확도 확인용 배열도 만든다 (이때만 평가 목록 겹침 검사를 끈다).
원본 크기(높이, 너비)를 옆 .json 에 남긴다 (상자를 원본 좌표로 되돌릴 때 필요).

    .venv/Scripts/python.exe -I hailo/make_calib.py --kitti D:/datasets/KITTI --split splits/internal_val.txt \
        --eval --out D:/hailo_work/internal_val_1000.npy

본선 NPU 경로(키우지 않는 letterbox, backends.HAILO_SCALEUP = False)용 보정 배열과 평가 배열:

    .venv/Scripts/python.exe -I hailo/make_calib.py --kitti D:/datasets/KITTI --no-scaleup \
        --out D:/hailo_work/calib_1024_noup.npy
    .venv/Scripts/python.exe -I hailo/make_calib.py --kitti D:/datasets/KITTI --split splits/internal_val.txt \
        --eval --no-scaleup --out D:/hailo_work/internal_val_1000_noup.npy
"""
import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "bench"))
import cv2  # noqa: E402

import kitti_pipeline as kp  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--kitti", type=Path, required=True, help="KITTI 루트 (training/image_2 가 있는 곳)")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--split", type=Path, default=REPO / "splits" / "calibration.txt")
    ap.add_argument("--eval", action="store_true", help="평가용 배열 (평가 목록 겹침 검사를 끈다)")
    ap.add_argument("--no-scaleup", action="store_true",
                    help="본선 NPU 경로처럼 키우지 않는 letterbox 로 만든다 (backends.HAILO_SCALEUP = False). "
                         "평가용 배열(--eval)과 보정 배열 모두에 쓴다: 보정 이미지는 실행 때와 같은 전처리여야 한다. "
                         "build_l1 의 양자화 HAR 는 키우는 letterbox 의 calib_1024.npy 로 보정했다")
    args = ap.parse_args()

    ids = kp.read_ids(args.split)
    held_out = set(kp.read_ids(REPO / "splits" / "internal_val.txt")) | set(kp.read_ids(REPO / "eval_val.txt"))
    overlap = held_out.intersection(ids)
    if overlap and not args.eval:
        raise SystemExit(f"보정 목록이 평가 목록과 {len(overlap)}장 겹칩니다: {sorted(overlap)[:5]}")
    shapes = {}

    args.out.parent.mkdir(parents=True, exist_ok=True)
    data = np.lib.format.open_memmap(args.out, mode="w+", dtype=np.uint8,
                                     shape=(len(ids), kp.IMG_H, kp.IMG_W, 3))
    for i, sample_id in enumerate(ids):
        path = args.kitti / "training" / "image_2" / f"{sample_id}.png"
        image = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if image is None:
            raise FileNotFoundError(path)
        shapes[sample_id] = list(image.shape[:2])
        data[i] = kp.letterbox_rgb(image, scaleup=not args.no_scaleup)
        if (i + 1) % 256 == 0:
            print(f"{i + 1}/{len(ids)}", flush=True)
    data.flush()
    del data
    meta = {"split": args.split.name, "ids": ids, "shapes_hw": shapes, "scaleup": not args.no_scaleup}
    args.out.with_suffix(".json").write_text(json.dumps(meta) + "\n", encoding="utf-8")

    digest = hashlib.sha256(args.out.read_bytes()).hexdigest()
    print(f"wrote {args.out}  shape ({len(ids)}, {kp.IMG_H}, {kp.IMG_W}, 3) uint8 RGB  "
          f"ids sha256 {kp.ids_sha256(ids)[:16]}  file sha256 {digest[:16]}")


if __name__ == "__main__":
    main()
