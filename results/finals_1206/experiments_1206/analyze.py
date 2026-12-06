"""Report experiments of 2026-12-06: tables and figures from the copied Pi logs (not official runs).

    python analyze.py <results dir>        e.g. results  (holds logs/ and progress.log)

Writes <results dir>/summary.md and fig_*.png. Every number comes from the unmodified harness files
(result.json, samples.csv) or the CSV of diverse_latency.py. Runs that are missing are skipped.
"""
import csv
import json
import re
import statistics as st
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

RES = Path(sys.argv[1])
LOGS = RES / "logs"
plt.rcParams.update({"font.family": "Malgun Gothic", "axes.unicode_minus": False, "font.size": 9})
INK, MUTED, GRID = "#191919", "#666666", "#e6e6e6"
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"   # categorical slots 1-3 (validated set)
TARGETS = {"thr": 75.0, "p50": 13.3, "p99": 16.7, "mem": 130.0, "cold": 2.0, "drift": 1.03}
OFFICIAL = {"thr": 85.3576, "p50": 11.690, "p99": 12.077, "mem": 116.4, "cold": 1.354, "drift": 0.9999}


def load(name):
    p = LOGS / name / "result.json"
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


def style(ax):
    ax.grid(color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    ax.tick_params(colors=MUTED, labelsize=7.5)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color("#bbbbbb")


def row(r):
    t = r["latency_ms"]["total"]
    seg = {k: r["latency_ms"].get(k, {}).get("p50") for k in ("pre", "infer", "post")}
    return dict(thr=r["throughput_per_s"], p50=t["p50"], p99=t["p99"], max=t["max"], mem=r["peak_rss_mb"],
                cold=r["cold_start_s"], drift=r["latency_drift_excl_first_min"], temp=r["temp_max_c"],
                mhz=r["cpu_khz_min"] / 1000 if r.get("cpu_khz_min") else None, inflight=r["avg_in_flight"],
                exit=r["child_exit_code"], n=r["iterations"], **seg)


md = ["# 12/6 보고서용 추가 실험 결과 (공식 측정 아님)", "",
      "모든 실험은 공식 측정(12/6 13:27, 콜드)이 끝난 뒤 같은 Pi에서 했다. 하네스는 같은 0.9.2, `--label test`, "
      "캐시가 데워진 상태(웜)다. 제출 시스템 `~/bench`는 읽기만 했고, 바꾼 변형은 `~/exp` 아래 복사본에서 돌렸다.", ""]

# ── 1. ablation ─────────────────────────────────────────────────────────────
ABL = [("abl_a0_1127system_10min", "A0 11/27 시스템 (예전 HEF, 전체 OpenCV)"),
       ("abl_a1_cvt_10min", "A1 + 색 변환을 미리 채운 버퍼에"),
       ("abl_a2_cvt_headless_10min", "A2 + 화면 없는 OpenCV"),
       ("abl_a3_nhcw_oldhef_10min", "A3 + 장치 순서(NHCW) 입력"),
       ("abl_a4_final_10min", "A4 + 최적화 최대 HEF = 최종"),
       ("abl_a5_final_pipe_10min", "A5 최종 + 2단 파이프라인 (참고)")]
abl = [(label, row(r)) for name, label in ABL if (r := load(name))]
if abl:
    md += ["## 1. 개선 하나씩 더하기 (10분씩, 같은 조건)", "",
           "| 단계 | 처리율 (장/초) | 지연 중앙값 p50 (ms) | 지연 p99 (ms) | 전처리 | 추론 | 후처리 | 최대 메모리 (MB) | 동시 처리 장수 |",
           "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for label, x in abl:
        md.append(f"| {label} | {x['thr']:.2f} | {x['p50']:.3f} | {x['p99']:.3f} | {x['pre']:.3f} | {x['infer']:.3f} | "
                  f"{x['post']:.3f} | {x['mem']:.1f} | {x['inflight']:.2f} |")
    base = abl[0][1]
    md += ["", "앞 단계 대비 p50 변화:"]
    for (l0, x0), (l1, x1) in zip(abl, abl[1:]):
        md.append(f"- {l1.split(' ')[0]}: {x1['p50'] - x0['p50']:+.3f} ms, 처리율 {x1['thr'] - x0['thr']:+.2f}/s")
    fin = dict(abl).get("A4 + 최적화 최대 HEF = 최종")
    if fin:
        md.append(f"- A0 → A4 전체: p50 {base['p50']:.3f} → {fin['p50']:.3f} ms ({fin['p50'] / base['p50']:.2f}배), "
                  f"처리율 {base['thr']:.2f} → {fin['thr']:.2f}/s ({fin['thr'] / base['thr']:.2f}배)")
    a5 = dict(abl).get("A5 최종 + 2단 파이프라인 (참고)")
    if a5:
        md.append("- A5는 전처리와 NPU를 겹치므로 구간 시간을 더해도 전체가 되지 않는다(그림에서 뺌). "
                  f"동시 처리 장수 {a5['inflight']:.2f}.")
    md.append("")

    seq = [(l, x) for l, x in abl if not l.startswith("A5")]   # A5 overlaps stages: its segments do not add up
    fig, ax = plt.subplots(figsize=(8.4, 0.55 * len(seq) + 1.3), dpi=200)
    labels = [l for l, _ in seq][::-1]
    xs = [x for _, x in seq][::-1]
    y = range(len(xs))
    left = [0.0] * len(xs)
    for key, color, name in (("pre", ORANGE, "전처리"), ("infer", BLUE, "추론 (NPU + HailoRT)"), ("post", AQUA, "후처리")):
        vals = [x[key] for x in xs]
        ax.barh(y, vals, left=left, color=color, height=0.6, edgecolor="white", linewidth=1.0, label=name)
        left = [a + b for a, b in zip(left, vals)]
    for i, x in enumerate(xs):
        ax.text(left[i] + 0.25, i, f"p50 {x['p50']:.2f} ms · {x['thr']:.1f}장/초", va="center", fontsize=7.5, color=INK)
    ax.set_yticks(list(y), labels, fontsize=8, color=INK)
    ax.set_xlim(0, max(left) * 1.45)
    ax.set_xlabel("구간별 지연 중앙값 (ms)", fontsize=8, color=MUTED)
    ax.set_title("개선을 하나씩 더할 때의 지연 (각 10분, 같은 하네스)", fontsize=10, color=INK, loc="left")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.22), fontsize=7.5, frameon=False, ncol=3)
    style(ax)
    ax.grid(axis="y", visible=False)
    fig.tight_layout()
    fig.savefig(RES / "fig_ablation.png", bbox_inches="tight")
    plt.close(fig)

# ── 2. per-image latency on 1,000 eval_val images ────────────────────────────
csv_path = LOGS / "diverse_latency_eval_val.csv"
if csv_path.exists():
    with csv_path.open(newline="") as f:
        rows = [r for r in csv.DictReader(f) if r["pass"] == "2"]
    tot = sorted(float(r["total_ms"]) for r in rows)
    det = [int(r["detections"]) for r in rows]
    tms = [float(r["total_ms"]) for r in rows]
    sizes = {}
    for r in rows:
        sizes.setdefault(f"{r['width']}x{r['height']}", []).append(float(r["total_ms"]))

    def pct(v, q):
        v = sorted(v)
        k = (len(v) - 1) * q / 100
        lo, hi = int(k), min(int(k) + 1, len(v) - 1)
        return v[lo] + (v[hi] - v[lo]) * (k - lo)

    corr = st.correlation(det, tms)
    md += ["## 2. 사진마다 다른 지연 (eval_val 1,000장, 사진 크기·물체 수가 제각각)", "",
           f"- 사진 {len(rows)}장, 두 번째 바퀴 기준. 전체 지연 p50 {pct(tms, 50):.3f} ms, p99 {pct(tms, 99):.3f} ms, "
           f"최대 {max(tms):.3f} ms, 평균 {st.mean(tms):.3f} ms.",
           f"- 사진 한 장의 검출 수: 중앙값 {st.median(det):.0f}, 최대 {max(det)}. 검출 수와 지연의 상관계수 {corr:.3f}.",
           "", "| 사진 크기 | 장수 | 지연 p50 (ms) | p99 (ms) |", "|---|---:|---:|---:|"]
    for k, v in sorted(sizes.items(), key=lambda kv: -len(kv[1])):
        md.append(f"| {k} | {len(v)} | {pct(v, 50):.3f} | {pct(v, 99):.3f} |")
    md.append("")

    fig, axes = plt.subplots(1, 2, figsize=(9.0, 3.2), dpi=200)
    ax = axes[0]
    ax.hist(tms, bins=40, color=BLUE, edgecolor="white", linewidth=0.6)
    over = sum(t > TARGETS["p50"] for t in tms)
    ax.set_title(f"사진 {len(tms):,}장의 지연 분포 · p99 {pct(tms, 99):.2f} ms · 목표 p50 13.3 넘은 사진 {over}장",
                 fontsize=9, color=INK, loc="left")
    ax.set_xlabel("한 장 처리 시간 (ms)", fontsize=8, color=MUTED)
    ax.set_ylabel("사진 수", fontsize=8, color=MUTED)
    style(ax)
    ax = axes[1]
    ax.scatter(det, tms, s=9, color=BLUE, alpha=0.55, linewidths=0)
    ax.set_title(f"검출 수와 지연 · 상관계수 {corr:.2f}", fontsize=9, color=INK, loc="left")
    ax.set_xlabel("한 장의 검출 수 (점수 0.25 이상)", fontsize=8, color=MUTED)
    ax.set_ylabel("한 장 처리 시간 (ms)", fontsize=8, color=MUTED)
    style(ax)
    fig.tight_layout()
    fig.savefig(RES / "fig_image_latency.png", bbox_inches="tight")
    plt.close(fig)

# ── 3. other conditions on the final system ─────────────────────────────────
COND = [("abl_a4_final_10min", "보통 (다른 프로그램 없음)"),
        ("load2cores_final_10min", "CPU 코어 2개를 다른 프로그램이 100% 사용"),
        ("load4cores_final_5min", "CPU 코어 4개 모두 다른 프로그램이 100% 사용 (5분)"),
        ("conf0001_final_5min", "점수 임계값 0.001 (정확도 채점 설정, 5분)"),
        ("final_60min", "60분 연속")]
cond = [(label, row(r)) for name, label in COND if (r := load(name))]
if cond:
    md += ["## 3. 최종 시스템을 다른 조건에서", "",
           "| 조건 | 처리율 (장/초) | p50 (ms) | p99 (ms) | 최대 (ms) | 최대 메모리 (MB) | 변화율 (첫 1분 제외) | 최고 온도 (℃) | 최저 CPU 클럭 (MHz) |",
           "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for label, x in cond:
        md.append(f"| {label} | {x['thr']:.2f} | {x['p50']:.3f} | {x['p99']:.3f} | {x['max']:.3f} | {x['mem']:.1f} | "
                  f"{x['drift']:.4f} | {x['temp']:.1f} | {x['mhz']:.0f} |")
    md.append("")
    ok = lambda x: all([x["thr"] >= TARGETS["thr"], x["p50"] <= TARGETS["p50"], x["p99"] <= TARGETS["p99"],
                        x["mem"] <= TARGETS["mem"], x["drift"] <= TARGETS["drift"]])
    md.append("선언 목표(75장/초, p50 13.3, p99 16.7, 130 MB, 변화율 1.03) 충족: " +
              ", ".join(f"{l.split(' (')[0]} {'충족' if ok(x) else '미달'}" for l, x in cond))
    md.append("")

    # figure: throughput and latency per condition (two panels: different units, never a dual axis)
    SHORT = {"abl_a4_final_10min": "보통 (단독 실행)", "final_60min": "60분 연속",
             "conf0001_final_5min": "점수 임계값 0.001", "load2cores_final_10min": "CPU 2코어 다른 프로그램",
             "load4cores_final_5min": "CPU 4코어 다른 프로그램", "abl_a5_final_pipe_10min": "2단 파이프라인 (참고)"}
    figc = [(SHORT[n], row(r)) for n in SHORT if (r := load(n))][::-1]
    fig, axes = plt.subplots(1, 2, figsize=(9.0, 0.42 * len(figc) + 1.4), dpi=200, sharey=True)
    y = list(range(len(figc)))
    ax = axes[0]
    ax.barh(y, [x["thr"] for _, x in figc], color=BLUE, height=0.55)
    for i, (_, x) in enumerate(figc):
        ax.text(x["thr"] + 1.5, i, f"{x['thr']:.1f}", va="center", fontsize=7.5, color=INK)
    ax.axvline(TARGETS["thr"], color=MUTED, ls=":", lw=1)
    ax.text(TARGETS["thr"], len(figc) - 0.45, " 목표 75 이상", color=MUTED, fontsize=7.5, va="bottom")
    ax.set_yticks(y, [l for l, _ in figc], fontsize=8, color=INK)
    ax.set_xlim(0, 125)
    ax.set_title("처리율 (장/초)", fontsize=9, color=INK, loc="left")
    style(ax)
    ax.grid(axis="y", visible=False)
    ax = axes[1]
    h = 0.36
    ax.barh([i + h / 2 for i in y], [x["p50"] for _, x in figc], height=h, color=BLUE, label="p50 (중앙값)")
    ax.barh([i - h / 2 for i in y], [x["p99"] for _, x in figc], height=h, color=ORANGE, label="p99 (느린 쪽 1%)")
    for i, (_, x) in enumerate(figc):   # value inside the bar end, clear of the target lines
        ax.text(x["p50"] - 0.25, i + h / 2, f"{x['p50']:.1f}", va="center", ha="right", fontsize=7, color="white")
        ax.text(x["p99"] - 0.25, i - h / 2, f"{x['p99']:.1f}", va="center", ha="right", fontsize=7, color=INK)
    for v, name, ha in ((TARGETS["p50"], "p50 목표 13.3 ", "right"), (TARGETS["p99"], " p99 목표 16.7", "left")):
        ax.axvline(v, color=MUTED, ls=":", lw=1)
        ax.text(v, len(figc) - 0.45, name, color=MUTED, fontsize=7, va="bottom", ha=ha)
    ax.set_xlim(0, 24)
    ax.set_title("지연 (ms)", fontsize=9, color=INK, loc="left")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.12), fontsize=7.5, frameon=False, ncol=2)
    style(ax)
    ax.grid(axis="y", visible=False)
    fig.tight_layout()
    fig.savefig(RES / "fig_conditions.png", bbox_inches="tight")
    plt.close(fig)

r60 = load("final_60min")
if r60:
    pm = r60["per_minute"]
    with open(LOGS / "final_60min" / "samples.csv", newline="") as f:
        smp = list(csv.DictReader(f))
    fig, axes = plt.subplots(1, 2, figsize=(9.0, 3.0), dpi=200)
    ax = axes[0]
    m = [p["minute"] + 0.5 for p in pm]
    ax.plot(m, [p["p50"] for p in pm], color=BLUE, lw=2, label="p50")
    ax.plot(m, [p["p99"] for p in pm], color=ORANGE, lw=2, label="p99")
    for v, name in ((TARGETS["p50"], "목표 p50 13.3"), (TARGETS["p99"], "목표 p99 16.7")):
        ax.axhline(v, color=MUTED, ls=":", lw=1)
        ax.text(0.5, v, name, color=MUTED, fontsize=7.5, va="bottom")
    ax.set_ylim(10, 18)
    ax.set_xlim(0, len(pm))
    ax.legend(loc="center right", fontsize=7.5, frameon=False)
    ax.set_title(f"60분 1분별 지연 (ms) · 변화율 {r60['latency_drift_excl_first_min']:.4f}", fontsize=9, color=INK, loc="left")
    ax.set_xlabel("측정 시작 후 (분)", fontsize=8, color=MUTED)
    style(ax)
    ax = axes[1]
    by_min = {}  # 1-s samples -> per-minute mean and range (the raw 1-s line is a 1-2 ℃ sensor-noise band)
    for s in smp:
        if s["temp_max_c"]:
            by_min.setdefault(int(float(s["t_s"]) // 60), []).append(float(s["temp_max_c"]))
    ks = sorted(k for k in by_min if k < len(pm))
    xm = [k + 0.5 for k in ks]
    ax.fill_between(xm, [min(by_min[k]) for k in ks], [max(by_min[k]) for k in ks],
                    color=BLUE, alpha=0.15, lw=0, label="1분 안의 최저~최고")
    ax.plot(xm, [sum(by_min[k]) / len(by_min[k]) for k in ks], color=BLUE, lw=2, label="1분 평균")
    ax.legend(loc="lower right", fontsize=7.5, frameon=False)
    ax.axhline(80, color=MUTED, ls=":", lw=1)
    ax.text(len(pm), 80, "Pi 클럭 제한 시작 80 ℃", color=MUTED, fontsize=7.5, ha="right", va="bottom")
    ax.set_ylim(35, 85)
    ax.set_xlim(0, len(pm))
    ax.set_title(f"Pi 온도 (℃) · 최고 {r60['temp_max_c']}", fontsize=9, color=INK, loc="left")
    ax.set_xlabel("측정 시작 후 (분)", fontsize=8, color=MUTED)
    style(ax)
    fig.tight_layout()
    fig.savefig(RES / "fig_60min.png", bbox_inches="tight")
    plt.close(fig)

# ── 4. simulated cold starts ─────────────────────────────────────────────────
cs = [(rnd, row(r)) for rnd in ["cold1", "cold2", "cold3", "cold4", "cold5", "warm"] if (r := load(f"coldsim_final_{rnd}"))]
if cs:
    colds = [x["cold"] for k, x in cs if k.startswith("cold")]
    md += ["## 4. 시작 시간(콜드 스타트) 반복 (캐시 비우기 흉내 5번 + 웜 1번, 1분씩)", "",
           "| 회차 | 시작 시간 (s) | 최대 메모리 (MB) | 처리율 | p50 (ms) |", "|---|---:|---:|---:|---:|"]
    for k, x in cs:
        md.append(f"| {k} | {x['cold']:.3f} | {x['mem']:.1f} | {x['thr']:.2f} | {x['p50']:.3f} |")
    if colds:
        md += ["", f"- 캐시 비운 5번: 평균 {st.mean(colds):.3f} s, 최소 {min(colds):.3f}, 최대 {max(colds):.3f} "
                   f"(공식 콜드 측정 {OFFICIAL['cold']} s, 목표 {TARGETS['cold']} s)."]
    md.append("")

# ── 5. the NPU alone: hailortcli run, batch 1/2/4/8 ─────────────────────────
CR, LF = chr(13), chr(10)   # hailortcli redraws its progress line with carriage returns


def run2_json(name):
    """hailortcli run2 -j output: (network-group dict, device dict) or None."""
    p = LOGS / f"{name}.json"
    if not p.exists():
        return None
    j = json.loads(p.read_text(encoding="utf-8"))
    return j["network_groups"][0], (j.get("devices") or [{}])[0]


hc = []
for b in (1, 2, 4, 8):
    lat, fps = run2_json(f"hailortcli2_full_b{b}"), run2_json(f"hailortcli2_fps_b{b}")
    if lat or fps:
        hw = float(lat[0]["hw_latency"]) if lat else None
        ov = float(lat[0]["overall_latency"]) if lat else None
        f_ = float(fps[0]["FPS"]) if fps else None
        hc.append((b, f_, hw, ov))
if hc:
    md += ["## 5. NPU만 돌리기 (hailortcli run2, 무작위 입력, Python 전처리·후처리 없음)", "",
           "| 배치 | 처리율 (장/초, 15초, 여러 장 겹쳐 보냄) | NPU 칩 처리 시간 (ms, 한 번에 한 묶음) | HailoRT 전체 지연 (ms, 한 묶음) | 한 장당 전체 지연 (ms) |",
           "|---:|---:|---:|---:|---:|"]
    for b, f_, hw, ov in hc:
        md.append(f"| {b} | {f'{f_:.1f}' if f_ else '-'} | {f'{hw:.2f}' if hw else '-'} | {f'{ov:.2f}' if ov else '-'} | "
                  f"{f'{ov / b:.2f}' if ov else '-'} |")
    md += ["",
           "- 지연 측정(`--measure-latency`)을 켜면 run2는 한 번에 한 묶음씩 보내고 처리율을 내지 않아서, 처리율은 따로 쟀다.",
           "- 'NPU 칩 처리 시간'은 칩 안에서 걸린 시간, '전체 지연'은 HailoRT가 입력을 받아 상자 정리(NMS)까지 끝낸 시간이다. "
           "무작위 입력은 실제 사진보다 상자 후보가 많을 수 있어 전체 지연은 참고값이다.",
           "- Hailo-10H에서는 `hailortcli run`(run_extra.sh 8단계)이 지원되지 않고, `raw_async`(장치 스트림만), "
           "`--measure-power`(칩 전력)도 지원되지 않는다는 오류가 났다(로그 그대로 보관)."]
    tmp = run2_json("hailortcli2_fps_b1")
    if tmp and tmp[1].get("temperature"):
        t = tmp[1]["temperature"]
        md.append(f"- 이때 NPU 칩 온도: 평균 {t['average'].split()[0][:5]} ℃, 최고 {t['max'].split()[0][:5]} ℃.")
    md.append("")

# ── 6. board power from the Pi 5 PMIC (SoC, memory and I/O rails; the NPU card is not on these rails) ──
PM_RE = re.compile(r"^\s*(\S+)_([AV])\s+(?:current|volt)\(\d+\)=([-\d.]+)[AV]", re.M)


def pmic_watts(path, trim_head=15, trim_tail=5):
    """Mean of sum(V*I) over rails that report both, per 1-s sample; drops the first/last seconds (harness start/stop)."""
    blocks = path.read_text(encoding="utf-8", errors="replace").split(LF + "T ")
    w = []
    for blk in blocks:
        a, v = {}, {}
        for name, kind, val in PM_RE.findall(blk):
            (a if kind == "A" else v)[name] = float(val)
        if a and v:
            w.append(sum(a[k] * v[k] for k in a if k in v))
    w = w[trim_head:len(w) - trim_tail] if len(w) > trim_head + trim_tail + 10 else w
    return (st.mean(w), min(w), max(w), len(w)) if w else None


pm_rows = []
for name, label, run in (("power_idle_3min", "쉴 때 (아무것도 안 돌림)", None),
                         ("power_sync_3min", "최종 시스템 (한 장씩)", "power_sync_3min"),
                         ("power_pipe_3min", "2단 파이프라인 (참고)", "power_pipe_3min")):
    f = LOGS / f"{name}.pmic.txt"
    if f.exists() and (pwr := pmic_watts(f)):
        r = load(run) if run else None
        pm_rows.append((label, pwr, r["throughput_per_s"] if r else None))
if pm_rows:
    idle = pm_rows[0][1][0] if pm_rows[0][2] is None else None
    md += ["## 6. Pi 보드 전력 (Pi 5 전원 관리 칩 PMIC 읽기, 1초 간격)", "",
           "| 상태 | 평균 전력 (W) | 최저~최고 (W) | 처리율 (장/초) | 한 장당 에너지 (mJ) | 쉴 때 대비 늘어난 몫 (mJ/장) |",
           "|---|---:|---:|---:|---:|---:|"]
    for label, (mean, lo, hi, n), thr in pm_rows:
        per = f"{mean / thr * 1000:.1f}" if thr else "-"
        inc = f"{(mean - idle) / thr * 1000:.1f}" if thr and idle is not None else "-"
        md.append(f"| {label} | {mean:.2f} | {lo:.2f}~{hi:.2f} | {f'{thr:.2f}' if thr else '-'} | {per} | {inc} |")
    md += ["", "- PMIC는 Pi 본체(SoC·메모리·입출력) 전원 줄만 잰다. NPU 카드(M.2)의 전력은 들어가지 않으므로 "
               "'Pi 쪽 CPU 부담'의 비교로만 쓴다. 측정 시작 15초·끝 5초는 하네스 시작·종료라서 뺐다.", ""]

# ── progress log ─────────────────────────────────────────────────────────────
prog = RES / "progress.log"
if prog.exists():
    md += ["## 실행 기록 (Pi progress.log)", "", "```", prog.read_text(encoding="utf-8").strip(), "```", ""]

(RES / "summary.md").write_text("\n".join(md), encoding="utf-8")
print("\n".join(md))
print("figures:", sorted(p.name for p in RES.glob("fig_*.png")))
