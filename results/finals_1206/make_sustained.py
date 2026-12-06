"""Report section 6 (지속 운전 분석): 30-min official run, 2x2 panels from the unmodified harness log.

    python make_sustained.py <harness out dir, e.g. ../../pi_logs/final_cold_30min> <out.png>

Panels: per-minute latency p50/p99 with the declared targets, chip temperature, CPU clock, process memory.
"""
import csv
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

run, out = Path(sys.argv[1]), Path(sys.argv[2])
plt.rcParams.update({"font.family": "Malgun Gothic", "axes.unicode_minus": False, "font.size": 9})

result = json.loads((run / "result.json").read_text(encoding="utf-8"))
per_min = result["per_minute"]
with open(run / "samples.csv", newline="") as f:
    rows = [r for r in csv.DictReader(f)]
t_min = [float(r["t_s"]) / 60 for r in rows]
temp = [float(r["temp_max_c"]) if r["temp_max_c"] else None for r in rows]
mhz = [int(r["cpu_khz"]) / 1000 if r["cpu_khz"] else None for r in rows]
rss = [int(r["hwm_kb"]) / 1024 if r["hwm_kb"] else None for r in rows]

INK, MUTED, ACCENT, TARGET = "#222222", "#888888", "#2f6eb5", "#c0392b"
fig, axes = plt.subplots(2, 2, figsize=(9.0, 5.6), dpi=200)
fig.suptitle(f"30분 공식 측정 (2026-12-06, 재부팅 2분 뒤 콜드 캐시, 하네스 {result['harness_version']})",
             fontsize=10.5, fontweight="bold", color=INK)

ax = axes[0, 0]
minutes = [m["minute"] + 0.5 for m in per_min]
ax.plot(minutes, [m["p50"] for m in per_min], color=ACCENT, marker="o", ms=2.5, lw=1.2, label="p50")
ax.plot(minutes, [m["p99"] for m in per_min], color=ACCENT, marker="o", ms=2.5, lw=1.2, ls="--", label="p99")
ax.axhline(13.3, color=TARGET, lw=0.9, ls=":")
ax.axhline(16.7, color=TARGET, lw=0.9, ls=":")
ax.text(0.4, 13.3, "목표 p50 13.3", color=TARGET, ha="left", va="bottom", fontsize=7.5)
ax.text(0.4, 16.7, "목표 p99 16.7", color=TARGET, ha="left", va="bottom", fontsize=7.5)
total = result["latency_ms"]["total"]
ax.text(29.8, per_min[-1]["p99"] + 0.15, f"p99 (30분 전체 {total['p99']})", color=ACCENT, ha="right", va="bottom", fontsize=7.5)
ax.text(29.8, per_min[-1]["p50"] - 0.15, f"p50 (30분 전체 {total['p50']})", color=ACCENT, ha="right", va="top", fontsize=7.5)
ax.set_ylim(10, 18)
ax.set_title(f"1분별 지연 (ms) · 변화율 {result['latency_drift_excl_first_min']:.4f} (첫 1분 제외)", fontsize=9)

ax = axes[0, 1]
ax.plot(t_min, temp, color=ACCENT, lw=1.0)
ax.axhline(80, color=TARGET, lw=0.9, ls=":")
ax.text(29.8, 80, "Pi CPU 클럭 제한 시작 80 ℃", color=TARGET, ha="right", va="bottom", fontsize=7.5)
ax.set_ylim(35, 85)
ax.set_title(f"Pi 온도 (℃) · 최고 {result['temp_max_c']} ℃, 스로틀링 없음", fontsize=9)

ax = axes[1, 0]
ax.plot(t_min, mhz, color=ACCENT, lw=0.6, drawstyle="steps-post")
ax.set_ylim(1000, 2600)
ax.set_title("CPU 클럭 (MHz) · ondemand", fontsize=9)

ax = axes[1, 1]
ax.plot(t_min, rss, color=ACCENT, lw=1.0)
ax.axhline(130, color=TARGET, lw=0.9, ls=":")
ax.text(29.8, 130, "목표 130 MB", color=TARGET, ha="right", va="bottom", fontsize=7.5)
ax.set_ylim(0, 150)
ax.set_title(f"최대 메모리 (MiB, 하네스 peak_rss_mb와 같은 단위) · 최고 {result['peak_rss_mb']}", fontsize=9)

for ax in axes.flat:
    ax.set_xlim(0, 30)
    ax.grid(color="#e6e6e6", lw=0.6)
    ax.tick_params(colors=MUTED, labelsize=7.5)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color("#bbbbbb")
for ax in axes[1]:
    ax.set_xlabel("측정 시작 후 (분)", fontsize=8, color=MUTED)

fig.tight_layout(rect=(0, 0, 1, 0.95))
fig.savefig(out, bbox_inches="tight")
print("saved", out)
