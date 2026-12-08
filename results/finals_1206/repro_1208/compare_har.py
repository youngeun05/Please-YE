"""Compare two Hailo DFC build folders (original vs rebuilt) file by file, looking inside the HAR archives.

    python compare_har.py <original build dir> <rebuilt build dir>

A HAR is a tar archive; its own SHA-256 changes with tar timestamps and stored paths even when the network
and weights are identical, so this compares the members one by one and, for .npz members, array by array
(NaN-aware). For the quantized HAR it also counts INT8 weight values (`quant_kernel`) that differ.
HEF files are compared byte by byte.
"""
import io
import re
import sys
import tarfile
from collections import Counter
from pathlib import Path

import numpy as np

sys.stdout.reconfigure(encoding="utf-8")
A, B = Path(sys.argv[1]), Path(sys.argv[2])


def members(p):
    t = tarfile.open(p)
    return {m.name: t.extractfile(m).read() for m in t.getmembers() if m.isfile()}


def compare_npz(x, y):
    za = np.load(io.BytesIO(x), allow_pickle=True)
    zb = np.load(io.BytesIO(y), allow_pickle=True)
    real, qk_total, qk_diff, max_rel = [], 0, 0, 0.0
    for n in za.files:
        u, v = za[n], zb[n]
        if n.endswith("quant_kernel:0"):
            qk_total += u.size
            qk_diff += int((u != v).sum())
        same = np.array_equal(u, v, equal_nan=True) if u.dtype.kind == "f" else np.array_equal(u, v)
        if not same:
            real.append(n)
            if u.dtype.kind == "f" and u.shape == v.shape:
                rel = np.abs(u.astype(float) - v.astype(float)) / (np.abs(u.astype(float)) + 1e-9)
                max_rel = max(max_rel, float(np.nanmax(rel)))
    kinds = Counter(re.sub(r".*/", "", n) for n in real)
    print(f"    arrays {len(za.files)}, differing {len(real)}; quant_kernel values {qk_total}, differing {qk_diff}; "
          f"max relative difference of differing float arrays {max_rel:.4g}")
    if real:
        print("    differing kinds:", dict(kinds))


for har in ("yolo11n_kitti.har", "yolo11n_kitti_quantized.har"):
    pa, pb = A / har, B / har
    if not (pa.exists() and pb.exists()):
        continue
    print(f"== {har}")
    ma, mb = members(pa), members(pb)
    for k in sorted(set(ma) | set(mb)):
        x, y = ma.get(k), mb.get(k)
        print(f"  {k}: {'SAME' if x == y else 'DIFF'} ({len(x or b'')} / {len(y or b'')} bytes)")
        if x != y and k.endswith(".npz") and x and y:
            compare_npz(x, y)

for hef in ("yolo11n_kitti_h10.hef",):
    pa, pb = A / hef, B / hef
    if pa.exists() and pb.exists():
        a, b = pa.read_bytes(), pb.read_bytes()
        n = sum(1 for p, q in zip(a, b) if p != q) + abs(len(a) - len(b))
        print(f"== {hef}: sizes {len(a)} / {len(b)}, differing bytes {n}")
