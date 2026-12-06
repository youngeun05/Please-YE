"""emulate_har.py 의 npz -> KITTI txt -> 예선 평가기(evaluate_kitti.py) 로 채점 (PC, Windows .venv).

상자 변환은 Pi 의 HailoBackend 와 똑같이 bench/backends.hailo_nms_to_det 를 쓴다.

    .venv/Scripts/python.exe -I hailo/score_emulation.py --npz D:/hailo_work/build_v1/emu_quantized_internal_val.npz \
        --split splits/internal_val.txt --out D:/hailo_work/build_v1/preds_quantized
"""
import argparse
import subprocess
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "bench"))
import kitti_pipeline as kp  # noqa: E402
from backends import hailo_nms_to_det  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--npz", type=Path, required=True)
    ap.add_argument("--split", type=Path, required=True, help="채점 범위 (npz 의 id 와 같아야 한다)")
    ap.add_argument("--out", type=Path, required=True, help="KITTI txt 를 쓸 폴더")
    ap.add_argument("--kitti", type=Path, default=Path("D:/datasets/KITTI"))
    ap.add_argument("--conf", type=float, default=0.001)
    ap.add_argument("--max-det", type=int, default=300)
    ap.add_argument("--no-scaleup", action="store_true",
                    help="npz 의 입력을 make_calib.py --eval --no-scaleup 으로 만들었을 때 (상자 좌표 복원을 맞춘다)")
    args = ap.parse_args()

    z = np.load(args.npz)
    ids = [str(i) for i in z["ids"]]
    split_ids = kp.read_ids(args.split)
    if ids != split_ids:
        raise SystemExit(f"npz 의 id {len(ids)}개가 {args.split.name} ({len(split_ids)}개) 와 다릅니다")
    args.out.mkdir(parents=True, exist_ok=True)
    total = 0
    for sample_id, per_class, hw in zip(ids, z["boxes"], z["shapes_hw"]):
        det = hailo_nms_to_det(list(per_class), (int(hw[0]), int(hw[1]), 3), args.conf, args.max_det,
                               scaleup=not args.no_scaleup)
        total += len(det)
        (args.out / f"{sample_id}.txt").write_text(kp.kitti_lines(det), encoding="utf-8", newline="\n")
    print(f"{len(ids)} files, {total} detections -> {args.out}", flush=True)

    result = args.out.with_suffix(".json")
    subprocess.run([sys.executable, "-I", str(REPO / "scripts" / "evaluate_kitti.py"), "--kitti-root", str(args.kitti),
                    "--split", str(args.split), "--predictions", str(args.out), "--output", str(result)], check=True)


if __name__ == "__main__":
    main()
