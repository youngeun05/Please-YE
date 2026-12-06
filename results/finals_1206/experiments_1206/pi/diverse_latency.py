"""Pi: per-image latency of the FINAL system on the 1,000 eval_val images (not a harness run).

    ~/bench/.venv/bin/python3 -u diverse_latency.py <out.csv>

Same backend calls as run.sh (prepare -> infer -> detect, conf 0.25, iou 0.7, max_det 300). Decoding the PNG is
outside the timing, like the harness scenario (frames already in a camera buffer). Two passes over the list; the
summary uses pass 2. ~/bench is only imported, never written.
"""
import csv
import sys
import time
from pathlib import Path

HOME = Path.home()
BENCH = HOME / "bench"
sys.path.insert(0, str(BENCH))

import cv2  # noqa: E402
import numpy as np  # noqa: E402

import kitti_pipeline as kp  # noqa: E402
from backends import make_backend  # noqa: E402

CONF, IOU, MAX_DET = 0.25, 0.7, 300
out = Path(sys.argv[1])
ids = [line.strip() for line in open(HOME / "splits" / "eval_val.txt") if line.strip()]
img_dir = HOME / "kitti" / "training" / "image_2"

backend = make_backend("hailo", BENCH / "models" / "yolo11n_kitti_h10.hef", 4, conf=CONF, iou=IOU, max_det=MAX_DET)
print(f"backend {backend.name} ({backend.version}) model sha256 {kp.file_sha256(BENCH / 'models' / 'yolo11n_kitti_h10.hef')}",
      flush=True)
first = cv2.imread(str(img_dir / f"{ids[0]}.png"), cv2.IMREAD_COLOR)
for _ in range(3):
    backend.detect(backend.infer(backend.prepare(first)), first.shape, CONF, IOU, MAX_DET)

rows = []
for rep in (1, 2):
    for sample_id in ids:
        img = cv2.imread(str(img_dir / f"{sample_id}.png"), cv2.IMREAD_COLOR)
        t0 = time.perf_counter()
        x = backend.prepare(img)
        t1 = time.perf_counter()
        y = backend.infer(x)
        t2 = time.perf_counter()
        det = backend.detect(y, img.shape, CONF, IOU, MAX_DET)
        t3 = time.perf_counter()
        rows.append([rep, sample_id, img.shape[1], img.shape[0], (t1 - t0) * 1e3, (t2 - t1) * 1e3, (t3 - t2) * 1e3,
                     (t3 - t0) * 1e3, len(det)])

with out.open("w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["pass", "id", "width", "height", "pre_ms", "infer_ms", "post_ms", "total_ms", "detections"])
    w.writerows(rows)

p2 = np.array([r[4:] for r in rows if r[0] == 2], dtype=float)
names = ["pre", "infer", "post", "total", "detections"]
for k, name in enumerate(names):
    col = p2[:, k]
    print(f"{name:10s} p50 {np.percentile(col, 50):8.3f}  p99 {np.percentile(col, 99):8.3f}  max {col.max():8.3f}  "
          f"mean {col.mean():8.3f}", flush=True)
corr = np.corrcoef(p2[:, 4], p2[:, 3])[0, 1]
print(f"corr(detections, total) {corr:.3f}; images {len(p2)}", flush=True)
