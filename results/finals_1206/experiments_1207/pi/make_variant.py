"""Make a run.sh variant for the 12/7 speed-up trials (copy of the submitted run.sh plus 1-2 lines).

    python3 make_variant.py <src run.sh> <dst run.sh> [--affinity 3] [--cv2-threads 1] [--gc-off]

--affinity: os.sched_setaffinity before the backend is created, so HailoRT and OpenCV worker threads inherit it.
--cv2-threads: cv2.setNumThreads.  --gc-off: gc.freeze() + gc.disable() just before the timed loop.
Pre/infer/post code and the bytes sent to the NPU are unchanged.
"""
import argparse
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("src", type=Path)
ap.add_argument("dst", type=Path)
ap.add_argument("--affinity", default="")
ap.add_argument("--cv2-threads", type=int, default=0)
ap.add_argument("--gc-off", action="store_true")
a = ap.parse_args()

s = a.src.read_text(encoding="utf-8")


def sub(old, new):
    global s
    assert s.count(old) == 1, old
    s = s.replace(old, new)


if a.affinity:
    cores = "{" + ", ".join(c for c in a.affinity.split(",")) + "}"
    sub("import os\n", f"import os\nos.sched_setaffinity(0, {cores})   # 12/7 trial: run on these cores only\n")
if a.cv2_threads:
    sub("from backends import make_backend\n",
        f"from backends import make_backend\nkp.cv2.setNumThreads({a.cv2_threads})   # 12/7 trial\n")
if a.gc_off:
    sub("running = True\n", "import gc\ngc.collect(); gc.freeze(); gc.disable()   # 12/7 trial\nrunning = True\n")
a.dst.write_text(s, encoding="utf-8", newline=chr(10))
a.dst.chmod(0o755)
print(a.dst, "affinity", a.affinity or "-", "cv2", a.cv2_threads or "-", "gc_off", a.gc_off)
