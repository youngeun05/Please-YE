"""Pi: repeat the simulated cold-cache start of the FINAL system (not an official run).

    cd ~ && python3 -u cold_sim_repeat.py      (env: ROUNDS=5, OUT=~/exp/logs)

Same method as final_run_tools/cold_sim_pi.py (validated 11/27 against an official cold run): posix_fadvise
DONTNEED on every file under Python, the system libraries, /usr/lib and ~/bench, then a 1-minute harness run of
~/bench/run.sh. ROUNDS cold rounds, then one warm round. ~/bench is only read.
"""
import json
import os
import subprocess
import sys
import time
from pathlib import Path

HOME = Path.home()
BENCH = HOME / "bench"
ROUNDS = int(os.environ.get("ROUNDS", "5"))
OUT = Path(os.environ.get("OUT", str(HOME / "exp" / "logs")))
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


OUT.mkdir(parents=True, exist_ok=True)
for rnd in [f"cold{i}" for i in range(1, ROUNDS + 1)] + ["warm"]:
    out = OUT / f"coldsim_final_{rnd}"
    if out.exists():
        sys.exit(f"{out} exists")
    note = "warm (right after the previous round)"
    if rnd.startswith("cold"):
        n, t = evict()
        note = f"dropped {n} files in {t:.1f} s"
        time.sleep(1.0)
    subprocess.run(["python3", str(HOME / "t2bench.py"), "--run", "./run.sh", "--minutes", "1", "--out", str(out),
                    "--team", "영은아부탁해", "--label", "test"], cwd=BENCH,
                   stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=False)
    r = json.loads((out / "result.json").read_text(encoding="utf-8"))
    lat = r["latency_ms"]["total"]
    print(f"{rnd}: cold_start {r['cold_start_s']} s, peak {r['peak_rss_mb']} MB, {r['throughput_per_s']}/s, "
          f"p50 {lat['p50']}, p99 {lat['p99']}, exit {r['child_exit_code']}  [{note}]", flush=True)
