"""HAR 을 PC 에서 에뮬레이션해 NMS 출력을 저장한다 (Pi 없이 양자화 정확도를 미리 본다).

    ~/hailo_dfc510/bin/python hailo/emulate_har.py --har <build>/yolo11n_kitti_quantized.har \
        --data /mnt/d/hailo_work/internal_val_1000.npy --out <build>/emu_quantized_internal_val.npz

--context quantized : 양자화(정수) 그대로 흉내 낸다 -> Pi 의 HEF 와 같은 수치를 기대한다.
--context fp        : 같은 HAR 의 부동소수점 경로 (양자화 전 기준선).
출력 npz: ids, shapes_hw(원본 크기), boxes (N, 클래스, 최대개수, 5) [y1, x1, y2, x2, score] 0~1 정규화.
채점은 PC 의 hailo/score_emulation.py 가 backends.hailo_nms_to_det -> evaluate_kitti.py 로 한다.
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np


def to_class_major(out, num_classes: int) -> np.ndarray:
    """에뮬레이터 NMS 출력을 (N, 클래스, 개수, 5) 로 맞춘다. 모양을 보고 축을 정한다."""
    arr = np.asarray(out, dtype=np.float32)
    if arr.ndim == 4 and arr.shape[1] == num_classes and arr.shape[2] == 5:      # (N, C, 5, K)
        return arr.transpose(0, 1, 3, 2)
    if arr.ndim == 4 and arr.shape[1] == num_classes and arr.shape[3] == 5:      # (N, C, K, 5)
        return arr
    raise SystemExit(f"모르는 NMS 출력 모양 {arr.shape}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--har", type=Path, required=True)
    ap.add_argument("--data", type=Path, required=True, help="make_calib.py --eval 결과 .npy (옆에 .json)")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--context", choices=("quantized", "fp"), default="quantized")
    ap.add_argument("--conf", type=float, default=0.001, help="NMS 점수 하한 (채점용)")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--chunk", type=int, default=64)
    ap.add_argument("--batch", type=int, default=8)
    args = ap.parse_args()

    from hailo_sdk_client import ClientRunner, InferenceContext

    meta = json.loads(args.data.with_suffix(".json").read_text(encoding="utf-8"))
    data = np.load(args.data, mmap_mode="r")
    n = args.limit or len(data)
    context = {"quantized": InferenceContext.SDK_QUANTIZED, "fp": InferenceContext.SDK_FP_OPTIMIZED}[args.context]

    runner = ClientRunner(har=str(args.har))
    chunks = []
    started = time.time()
    with runner.infer_context(context, nms_score_threshold=args.conf) as ctx:
        for start in range(0, n, args.chunk):
            batch = np.asarray(data[start:min(n, start + args.chunk)], dtype=np.float32)
            out = runner.infer(ctx, batch, batch_size=args.batch)
            if not chunks:
                desc = (f"ndarray {out.shape} {out.dtype}" if isinstance(out, np.ndarray)
                        else f"{type(out).__name__} len {len(out)}")
                print(f"raw output: {desc}", flush=True)
            chunks.append(to_class_major(out, 3))
            print(f"  {min(n, start + args.chunk)}/{n}  ({time.time() - started:.0f}s)", flush=True)

    boxes = np.concatenate(chunks)
    ids = meta["ids"][:n]
    np.savez_compressed(args.out, ids=np.array(ids), boxes=boxes,
                        shapes_hw=np.array([meta["shapes_hw"][i] for i in ids], dtype=np.int32),
                        context=args.context, conf=args.conf, har=str(args.har))
    kept = int((boxes[..., 4] > args.conf).sum())
    print(f"wrote {args.out}: {boxes.shape}, boxes above conf {kept}, {time.time() - started:.0f}s", flush=True)


if __name__ == "__main__":
    main()
