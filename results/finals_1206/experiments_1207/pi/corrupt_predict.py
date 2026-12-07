"""Accuracy under driving conditions: same loop as bench/predict_split.py, with one corruption applied to each
image before the unchanged pre/infer/post of the submitted code. Report experiment of 12/7, not a submitted file.

    python3 corrupt_predict.py --bench ~/bench --backend hailo --model ~/bench/models/yolo11n_kitti_h10.hef \
        --images ~/kitti/training/image_2 --split ~/splits/eval_val.txt --cond dark --out preds/dark_npu
"""
from __future__ import annotations

import argparse
import json
import platform
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--bench", type=Path, required=True, help="folder with kitti_pipeline.py and backends.py")
    ap.add_argument("--backend", choices=["cpu", "hailo"], required=True)
    ap.add_argument("--model", type=Path, required=True)
    ap.add_argument("--images", type=Path, required=True)
    ap.add_argument("--split", type=Path, required=True)
    ap.add_argument("--cond", required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--conf", type=float, default=0.001)
    ap.add_argument("--iou", type=float, default=0.7)
    ap.add_argument("--max-det", type=int, default=300)
    ap.add_argument("--threads", type=int, default=4)
    args = ap.parse_args()

    sys.path.insert(0, str(args.bench.resolve()))
    sys.path.insert(0, str(HERE))
    import cv2
    import kitti_pipeline as kp
    from backends import make_backend
    import corrupt

    ids = kp.read_ids(args.split)
    args.out.mkdir(parents=True, exist_ok=True)
    backend = make_backend(args.backend, args.model, args.threads, conf=args.conf, iou=args.iou, max_det=args.max_det)
    n_det = 0
    t0 = time.time()
    for k, sid in enumerate(ids, 1):
        image = cv2.imread(str(args.images / f"{sid}.png"), cv2.IMREAD_COLOR)
        image = corrupt.apply(image, args.cond, sid)
        det = backend.detect(backend.infer(backend.prepare(image)), image.shape, args.conf, args.iou, args.max_det)
        n_det += len(det)
        (args.out / f"{sid}.txt").write_text(kp.kitti_lines(det), encoding="utf-8", newline="\n")
        if k % 250 == 0 or k == len(ids):
            print(f"  {args.cond} {k}/{len(ids)} ({time.time() - t0:.0f}s)", flush=True)
    manifest = {"cond": args.cond, "cond_label": corrupt.LABELS[args.cond], "backend": backend.name,
                "runtime": backend.version, "model": args.model.name, "model_sha256": kp.file_sha256(args.model),
                "split": args.split.name, "split_ids": len(ids), "split_ids_sha256": kp.ids_sha256(ids),
                "conf": args.conf, "iou": args.iou, "max_det": args.max_det, "detections": n_det,
                "python": platform.python_version(), "numpy": __import__("numpy").__version__,
                "opencv": cv2.__version__, "machine": platform.machine(), "seconds": round(time.time() - t0, 1)}
    (args.out / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()
