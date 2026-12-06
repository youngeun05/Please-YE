"""Pi: simulated cold-cache start of the final system, measured by the harness itself (not an official run).
    ssh pi 'cd ~ && python3 -u -' < cold_sim_pi.py
Method validated on 11/27 (cvtest_pi.py): posix_fadvise(DONTNEED) on every file under Python, the system
libraries, /usr/lib and ~/bench drops their clean page cache without root. With the system OpenCV it gave
3.758 / 3.740 s versus the official cold run's 3.608 s.
Rounds: cold, cold, warm. Each: harness 0.9.2, 1 minute, ./run_hailo.sh, out ~/logs/coldsim_<tag>_<round>.
"""
import json
import os
import subprocess
import sys
import time
from pathlib import Path

HOME = Path.home()
BENCH = HOME / "bench"
TAG = os.environ.get("TAG", "nhcw")
RUN = os.environ.get("RUN", "./run_hailo.sh")
EVICT_TREES = ["/usr/lib/python3.13", "/usr/lib/python3", "/usr/lib/aarch64-linux-gnu", str(BENCH)]
EVICT_FLAT = ["/usr/lib", "/usr/bin", str(HOME)]


def evict():
    t0, count = time.perf_counter(), 0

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
    return count, time.perf_counter() - t0


for rnd in ("cold1", "cold2", "warm"):
    out = HOME / "logs" / f"coldsim_{TAG}_{rnd}"
    if out.exists():
        sys.exit(f"{out} exists")
    note = "warm"
    if rnd.startswith("cold"):
        n, t = evict()
        note = f"dropped {n} files in {t:.1f} s"
        time.sleep(1.0)
    subprocess.run(["python3", str(HOME / "t2bench.py"), "--run", RUN, "--minutes", "1", "--out", str(out),
                    "--team", "영은아부탁해", "--label", "test"], cwd=BENCH,
                   stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=False)
    r = json.loads((out / "result.json").read_text(encoding="utf-8"))
    lat = r["latency_ms"]["total"]
    print(f"{rnd}: cold_start {r['cold_start_s']} s, peak {r['peak_rss_mb']} MB, {r['throughput_per_s']}/s, "
          f"p50 {lat['p50']}, p99 {lat['p99']}, exit {r['child_exit_code']}  [{note}]", flush=True)
