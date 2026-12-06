"""Pi: where do the ~1.25 s of simulated cold start go in the final system, and does decoding the 30 camera
frames on 4 threads help? Prints only.   ssh pi 'cd ~ && python3 -u -' < cold_steps_pi.py
Same page-cache eviction as cold_sim_pi.py, then a fresh ~/bench/.venv python runs run_hailo.sh's start-up steps
with timestamps (time since spawn). Variants: seq = kp.load_frames (current), par = 4-thread cv2.imread
(must give identical frames). Rounds: cold seq, cold par, cold seq, cold par, warm seq, warm par.
"""
import os
import subprocess
import sys
import time
from pathlib import Path

HOME = Path.home()
BENCH = HOME / "bench"
PY = str(BENCH / ".venv" / "bin" / "python3")
EVICT_TREES = ["/usr/lib/python3.13", "/usr/lib/python3", "/usr/lib/aarch64-linux-gnu", str(BENCH)]
EVICT_FLAT = ["/usr/lib", "/usr/bin", str(HOME)]

CHILD = r'''
import os, sys, time
t_spawn = float(sys.argv[1]); variant = sys.argv[2]
marks = [("interpreter up", time.time() - t_spawn)]
def mark(step): marks.append((step, time.time() - t_spawn))
from pathlib import Path
BENCH = Path(os.environ["PLEASEYE_BENCH_DIR"]); sys.path.insert(0, str(BENCH))
import numpy as np; mark("import numpy")
import cv2; mark("import cv2")
import kitti_pipeline as kp
from backends import make_backend
mark("import kitti_pipeline + backends")
MODEL = BENCH / "models" / "yolo11n_kitti_h10.hef"
backend = make_backend("hailo", MODEL, 4, conf=0.25, iou=0.7, max_det=300); mark("make_backend (device, HEF, configure)")
ids = kp.read_ids(BENCH / "frames.txt")
if variant == "seq":
    frames = kp.load_frames(BENCH / "frames", ids)
else:
    from concurrent.futures import ThreadPoolExecutor
    with ThreadPoolExecutor(4) as ex:
        frames = list(ex.map(lambda i: cv2.imread(str(BENCH / "frames" / f"{i}.png"), cv2.IMREAD_COLOR), ids))
mark("load_frames x30 (" + variant + ")")
digest = __import__("hashlib").sha256(b"".join(f.tobytes() for f in frames)).hexdigest()[:16]
t0 = time.time(); info = (kp.file_sha256(MODEL), kp.ids_sha256(ids)); t_sha = time.time() - t0
marks.append(("model sha256 + ids hash", marks[-1][1] + t_sha))
for _ in range(2):
    backend.infer(backend.prepare(frames[0]))
mark("warm-up x2")
frame = frames[0]
det = backend.detect(backend.infer(backend.prepare(frame)), frame.shape, 0.25, 0.7, 300); mark("first frame")
print("FRAMES", digest)
prev = 0.0
for step, t in marks:
    print("STEP %-40s at %6.3f s  (+%.3f)" % (step, t, t - prev)); prev = t
'''


def evict():
    count = 0

    def drop_dir(root, recursive):
        nonlocal count
        try:
            entries = list(os.scandir(root))
        except OSError:
            return
        for e in entries:
            try:
                if e.is_file(follow_symlinks=False):
                    fd = os.open(e.path, os.O_RDONLY | os.O_NONBLOCK)
                    try:
                        os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
                    finally:
                        os.close(fd)
                    count += 1
                elif recursive and e.is_dir(follow_symlinks=False):
                    drop_dir(e.path, True)
            except OSError:
                pass

    for r in EVICT_TREES:
        drop_dir(r, True)
    for r in EVICT_FLAT:
        drop_dir(r, False)
    return count


env = dict(os.environ, PLEASEYE_BENCH_DIR=str(BENCH))
for rnd, variant in (("cold", "seq"), ("cold", "par"), ("cold", "seq"), ("cold", "par"), ("warm", "seq"), ("warm", "par")):
    if rnd == "cold":
        evict()
        time.sleep(1.0)
    out = subprocess.run([PY, "-u", "-c", CHILD, repr(time.time()), variant], capture_output=True, text=True, env=env,
                         cwd="/tmp", timeout=120)
    lines = [ln for ln in out.stdout.splitlines() if ln.startswith(("STEP", "FRAMES"))]
    total = [ln for ln in lines if "first frame" in ln]
    print(f"-- {rnd} {variant}: {total[0].split('at')[1].split('s')[0].strip() if total else 'n/a'} s to first frame",
          flush=True)
    for ln in lines:
        print("   " + ln, flush=True)
    if out.returncode:
        print("   stderr: " + " | ".join(out.stderr.strip().splitlines()[-3:]), flush=True)
