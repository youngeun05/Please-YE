"""정확도 측정용: 한 분할(eval_val 등)의 이미지를 같은 파이프라인으로 추론해 KITTI txt 로 저장.

run.sh 와 같은 백엔드·전처리·후처리를 쓰고, 점수 임계값만 AP 채점용(0.001)으로 낮춘다.
이 run 은 속도 측정이 아니다 (디스크에서 PNG 를 읽는다). 채점은 PC 의 예선 평가기로 한다.

    python3 predict_split.py --backend cpu --model models/yolo11n_kitti_1248x384_int8.onnx \
        --images ~/kitti/training/image_2 --split splits/eval_val.txt --out preds/eval_val_cpu_int8

eval_val 은 선언·최종 시스템 확인에만 쓴다. 설정을 고를 때는 internal_val 을 쓴다.
"""
from __future__ import annotations

import argparse
import json
import platform
import time
from pathlib import Path

import cv2

import kitti_pipeline as kp
from backends import make_backend


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--backend", default="cpu", choices=["cpu", "hailo"])
    parser.add_argument("--model", type=Path, required=True, help=".onnx (cpu) 또는 .hef (hailo)")
    parser.add_argument("--images", type=Path, required=True, help="KITTI training/image_2 폴더")
    parser.add_argument("--split", type=Path, required=True, help="id 목록 (예: splits/eval_val.txt)")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--conf", type=float, default=0.001, help="AP 채점용 (예선과 같음)")
    parser.add_argument("--iou", type=float, default=0.7)
    parser.add_argument("--max-det", type=int, default=300)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--limit", type=int, default=0, help="앞에서 N장만 (검산용)")
    args = parser.parse_args()

    ids = kp.read_ids(args.split)
    if args.limit:
        ids = ids[:args.limit]
    missing = [i for i in ids if not (args.images / f"{i}.png").is_file()]
    if missing:
        raise SystemExit(f"이미지 {len(missing)}장 없음, 예: {missing[:3]}")
    args.out.mkdir(parents=True, exist_ok=True)

    backend = make_backend(args.backend, args.model, args.threads,
                           conf=args.conf, iou=args.iou, max_det=args.max_det)
    started = time.time()
    for k, sample_id in enumerate(ids, 1):
        image = cv2.imread(str(args.images / f"{sample_id}.png"), cv2.IMREAD_COLOR)
        det = backend.detect(backend.infer(backend.prepare(image)), image.shape,
                             args.conf, args.iou, args.max_det)
        (args.out / f"{sample_id}.txt").write_text(kp.kitti_lines(det), encoding="utf-8", newline="\n")
        if k % 100 == 0 or k == len(ids):
            print(f"  {k}/{len(ids)}  ({time.time() - started:.0f}s)", flush=True)

    manifest = {
        "backend": backend.name, "runtime": backend.version,
        "model": args.model.name, "model_sha256": kp.file_sha256(args.model),
        "split": args.split.name, "split_ids": len(ids), "split_ids_sha256": kp.ids_sha256(ids),
        "conf": args.conf, "iou": args.iou, "max_det": args.max_det,
        "input": (f"{kp.IMG_W}x{kp.IMG_H} letterbox scaleup={getattr(backend, 'scaleup', True)}"
                  f" {getattr(backend, 'input_order', 'NCHW float32')}"),
        "python": platform.python_version(),
        "machine": platform.machine(), "seconds": round(time.time() - started, 1),
    }
    (args.out / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"저장: {args.out}  (manifest.json 포함)")
    print("PC00 에서 채점: python scripts/evaluate_kitti.py --kitti-root <KITTI> "
          f"--split splits/{args.split.name} --predictions <이 폴더> --output <결과.json>")


if __name__ == "__main__":
    main()
