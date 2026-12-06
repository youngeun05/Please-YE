"""Hailo 백엔드 검산: 같은 프레임에서 CPU 백엔드와 검출을 맞대 본다 (HEF 를 처음 받았을 때).

    .venv/bin/python3 compare_backends.py --hef models/<우리>.hef            # 속도용 conf 0.25
    .venv/bin/python3 compare_backends.py --hef models/<우리>.hef --conf 0.001 --limit 5
    # 우리 HEF 가 오기 전 연결 시험: COCO 예제 HEF 의 car·person 을 Car·Pedestrian 으로 바꿔 대조
    .venv/bin/python3 compare_backends.py --hef /usr/share/hailo-models/yolov11m_h10.hef --npu-class-map 2:0,0:1

CPU 검출마다 같은 클래스의 Hailo 검출 중 IoU 가 가장 큰 것을 찾아 0.7 이상이면 '일치'로 센다.
일치율이 낮으면 입력 채널 순서(RGB/BGR)·정규화·클래스 sigmoid·좌표 해석 중 하나가 어긋난 것이다.
CPU 는 ONNX Runtime INT8, Hailo 는 DFC 양자화라 몇 개 다른 것은 정상이다.
끝에 찍는 Hailo 시간은 하네스 밖에서 잰 참고값이다. 공식 숫자는 하네스로 잰다.
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np

import kitti_pipeline as kp
from backends import make_backend

HERE = Path(__file__).resolve().parent
MATCH_IOU = 0.7


def iou_matrix(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """xyxy (n, 4) x (m, 4) -> IoU (n, m)."""
    x1 = np.maximum(a[:, None, 0], b[None, :, 0])
    y1 = np.maximum(a[:, None, 1], b[None, :, 1])
    x2 = np.minimum(a[:, None, 2], b[None, :, 2])
    y2 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    area_a = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1])
    area_b = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.nan_to_num(inter / (area_a[:, None] + area_b[None, :] - inter))


def match(ref: np.ndarray, other: np.ndarray):
    """ref 검출마다 같은 클래스 other 검출과의 최대 IoU 와 그 짝의 점수 차, other 쪽 최대 IoU."""
    if not len(ref) or not len(other):
        return np.zeros(len(ref)), np.zeros(len(ref)), np.zeros(len(other))
    iou = iou_matrix(ref[:, :4], other[:, :4]) * (ref[:, None, 5] == other[None, :, 5])
    best = iou.argmax(axis=1)
    ref_best = iou[np.arange(len(ref)), best]
    score_diff = np.abs(ref[:, 4] - other[best, 4])
    return ref_best, score_diff, iou.max(axis=0)


def parse_class_map(text: str) -> dict[int, int]:
    """'2:0,0:1' -> {2: 0, 0: 1} (NPU 클래스 번호 -> 우리 클래스 번호)."""
    return {int(a): int(b) for a, b in (pair.split(":") for pair in text.split(",") if pair)}


def remap(det: np.ndarray, mapping: dict[int, int]) -> np.ndarray:
    """mapping 에 있는 클래스만 남기고 번호를 바꾼다."""
    det = det[np.isin(det[:, 5], list(mapping))].copy()
    det[:, 5] = [mapping[int(c)] for c in det[:, 5]]
    return det


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--hef", type=Path, required=True)
    parser.add_argument("--onnx", type=Path, default=HERE / "models" / "yolo11n_kitti_1248x384_int8.onnx")
    parser.add_argument("--frames", type=Path, default=HERE / "frames")
    parser.add_argument("--ids", type=Path, default=HERE / "frames.txt")
    parser.add_argument("--conf", type=float, default=0.25)
    parser.add_argument("--iou", type=float, default=0.7)
    parser.add_argument("--max-det", type=int, default=300)
    parser.add_argument("--limit", type=int, default=0, help="앞에서 N장만")
    parser.add_argument("--npu-class-map", default="",
                        help="예제 HEF 시험용. NPU 클래스 번호를 우리 번호로 바꾼다, 예: 2:0,0:1 "
                             "(COCO car->Car, person->Pedestrian). 지정하면 양쪽 모두 그 클래스만 비교")
    args = parser.parse_args()
    class_map = parse_class_map(args.npu_class_map)

    ids = kp.read_ids(args.ids)
    if args.limit:
        ids = ids[:args.limit]
    frames = kp.load_frames(args.frames, ids)
    cpu = make_backend("cpu", args.onnx)
    npu = make_backend("hailo", args.hef, conf=args.conf, iou=args.iou, max_det=args.max_det)
    print(f"cpu: {cpu.version}\nnpu: {npu.version}\nconf={args.conf} iou={args.iou} max_det={args.max_det}")
    for _ in range(2):                                   # 워밍업 (시간에서 뺀다)
        npu.infer(npu.prepare(frames[0]))

    n_ref = n_match = n_other = n_extra = 0
    score_diffs, ious, times = [], [], []
    for sample_id, frame in zip(ids, frames):
        det_c = cpu.detect(cpu.infer(cpu.prepare(frame)), frame.shape, args.conf, args.iou, args.max_det)
        t0 = time.perf_counter()
        tensor = npu.prepare(frame)
        t1 = time.perf_counter()
        out = npu.infer(tensor)
        t2 = time.perf_counter()
        det_n = npu.detect(out, frame.shape, args.conf, args.iou, args.max_det)
        t3 = time.perf_counter()
        times.append(((t1 - t0) * 1000, (t2 - t1) * 1000, (t3 - t2) * 1000))
        if class_map:
            det_n = remap(det_n, class_map)
            det_c = det_c[np.isin(det_c[:, 5], list(class_map.values()))]
        best, diff, other_best = match(det_c, det_n)
        ok = best >= MATCH_IOU
        n_ref += len(det_c)
        n_match += int(ok.sum())
        n_other += len(det_n)
        n_extra += int((other_best < MATCH_IOU).sum())
        score_diffs.extend(diff[ok].tolist())
        ious.extend(best[ok].tolist())
        print(f"{sample_id}: cpu {len(det_c):3d}  npu {len(det_n):3d}  일치 {int(ok.sum()):3d}")

    rate = n_match / n_ref if n_ref else float("nan")
    print(f"\n일치 {n_match}/{n_ref} = {rate:.1%} (IoU >= {MATCH_IOU}, 같은 클래스),"
          f" NPU 에만 있는 검출 {n_extra}/{n_other}")
    if ious:
        print(f"일치한 짝: 평균 IoU {np.mean(ious):.3f}, 평균 점수 차 {np.mean(score_diffs):.3f}")
    if n_ref and rate < 0.8:
        print("일치율이 낮습니다: 입력 채널 순서(RGB/BGR), HEF 안 정규화, 클래스 sigmoid, 출력 해석을 확인하세요.")
    pre, infer, post = (float(np.mean(col)) for col in zip(*times))
    total = pre + infer + post
    print(f"Hailo 시간(참고, 하네스 밖): pre {pre:.2f} + infer {infer:.2f} + post {post:.2f} = {total:.2f} ms"
          f"  -> 약 {1000 / total:.1f} 장/초")


if __name__ == "__main__":
    main()
