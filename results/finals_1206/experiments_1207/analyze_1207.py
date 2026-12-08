"""Report experiments of 2026-12-07: tables and figures (not official runs).

    python analyze_1207.py <dir> --ref <12/6 logs dir> --official <final_cold_30min dir>

<dir> holds results/logs (harness folders copied from the Pi), results/progress_1207.log and scores/*.json
(evaluate_kitti.py output for each image condition). Writes <dir>/results/summary.md and fig_*.png.
Every number comes from unmodified harness files (result.json, samples.csv) or the scorer's JSON.
"""
import argparse
import csv
import json
import re
import statistics as st
import sys
from pathlib import Path

import matplotlib

sys.stdout.reconfigure(encoding="utf-8")  # the summary printed at the end has "−"; a Korean Windows console (cp949) crashed on it
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ap = argparse.ArgumentParser()
ap.add_argument("root", type=Path)
ap.add_argument("--ref", type=Path, required=True, help="12/6 experiment logs (abl_a4_final_10min, load4cores_final_5min)")
ap.add_argument("--official", type=Path, required=True, help="logs/final_cold_30min of the official run")
args = ap.parse_args()
ROOT = args.root
RES = ROOT / "results"
LOGS = RES / "logs"
SC = ROOT / "scores"
plt.rcParams.update({"font.family": "Malgun Gothic", "axes.unicode_minus": False, "font.size": 9})
INK, MUTED, GRID = "#191919", "#666666", "#e6e6e6"
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"   # categorical slots 1-3 (validated set, as on 12/6)
TARGETS = {"thr": 75.0, "p50": 13.3, "p99": 16.7, "mem": 130.0, "drift": 1.03}
COND = ["clean", "dark", "bright", "noise", "blur", "fog", "jpeg"]
LABEL = {"clean": "원본", "dark": "어두움 (노출 30%)", "bright": "눈부심 (노출 180%)", "noise": "센서 노이즈 (σ=12)",
         "blur": "흔들림 (가로 9픽셀)", "fog": "안개 (회색 50% 섞음)", "jpeg": "JPEG 압축 (품질 20)"}


def load(d: Path):
    p = d / "result.json"
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


def samples(d: Path):
    p = d / "samples.csv"
    if not p.exists():
        return []
    with open(p, newline="") as f:
        return list(csv.DictReader(f))


def row(r, d: Path | None = None):
    t = r["latency_ms"]["total"]
    seg = {k: r["latency_ms"].get(k, {}).get("p50") for k in ("pre", "infer", "post")}
    out = dict(thr=r["throughput_per_s"], p50=t["p50"], p99=t["p99"], max=t["max"], mem=r["peak_rss_mb"],
               drift=r["latency_drift_excl_first_min"], temp=r["temp_max_c"],
               mhz_min=r["cpu_khz_min"] / 1000 if r.get("cpu_khz_min") else None, n=r["iterations"], **seg)
    if d is not None:
        k = [float(s["cpu_khz"]) for s in samples(d) if s.get("cpu_khz") and float(s["t_s"]) > 5]
        out["mhz_mean"] = st.mean(k) / 1000 if k else None
    return out


def style(ax):
    ax.grid(color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    ax.tick_params(colors=MUTED, labelsize=7.5)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color("#bbbbbb")


def f(v, nd=2):
    return "-" if v is None else f"{v:.{nd}f}"


prog = (RES / "progress_1207.log").read_text(encoding="utf-8") if (RES / "progress_1207.log").exists() else ""
md = ["# 12/7 보고서용 추가 실험 결과 (공식 측정 아님)", "",
      "12/6 공식 측정이 끝난 시스템을 그대로 두고, 같은 Pi에서 조건만 바꿔 쟀다. 하네스 0.9.2, `--label test`, 웜 상태다. "
      "제출 시스템 `~/bench`는 읽기만 했고, 바꾼 것은 `~/exp` 아래 복사본에서 돌렸다. 정확도는 eval_val 1,000장, "
      "점수 하한 0.001, 채점기는 제출 `eval/`과 같다. 결과를 보고 설정을 고르지 않았다(평가셋을 고르는 데 쓰지 않음).", ""]

# ── 12. repeatability ──────────────────────────────────────────────────────
m = re.search(r"end   repeat_eval_val_1207 exit (\d+) \| vs ~/bench/preds/eval_val_final: (\d+) differing \| vs zip eval/predictions: (\d+) differing", prog)
if m:
    md += ["## 12. NPU 결과가 매번 같은지", "",
           f"제출 코드와 HEF로 eval_val 1,000장 예측을 오늘 다시 만들어 11/28 예측과 제출 zip의 `eval/predictions`와 파일 단위로 비교했다. "
           f"다른 파일 수: 11/28 예측과 {m.group(2)}개, zip과 {m.group(3)}개 (종료 코드 {m.group(1)}). "
           "그 사이 재부팅·정전·수십 시간 운전이 있었는데도 NPU 출력이 바이트 단위로 같다.", ""]

# ── 13. accuracy under driving conditions ──────────────────────────────────
sc = {}
for c in COND:
    for kind in ("fp32", "npu"):
        p = SC / f"{c}_{kind}.json"
        if p.exists():
            r = json.loads(p.read_text(encoding="utf-8"))
            sc[(c, kind)] = dict(mean=r["mean_ap40_moderate"], **r["class_ap40_moderate"])
if sc:
    md += ["## 13. 주행 환경을 흉내 낸 사진에서의 정확도 (eval_val AP40, Moderate)", "",
           "사진마다 같은 변형을 PC와 Pi에서 바이트 단위로 똑같이 만들어(해시로 확인) 원래 FP32 모델(PC, ONNX Runtime)과 "
           "제출 NPU INT8 시스템(Pi)에 넣었다. 변형 코드는 `pi/corrupt.py`. 강도는 한 단계씩만 골랐다.", "",
           "| 조건 | FP32 평균 | NPU INT8 평균 | INT8 − FP32 | FP32 보행자 | NPU 보행자 | 원본 대비 FP32 | 원본 대비 NPU |",
           "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for c in COND:
        a, b = sc.get((c, "fp32")), sc.get((c, "npu"))
        if not (a and b):
            continue
        a0, b0 = sc[("clean", "fp32")], sc[("clean", "npu")]
        md.append(f"| {LABEL[c]} | {a['mean']:.2f} | {b['mean']:.2f} | {b['mean'] - a['mean']:+.2f} | {a['Pedestrian']:.2f} | "
                  f"{b['Pedestrian']:.2f} | {a['mean'] - a0['mean']:+.2f} | {b['mean'] - b0['mean']:+.2f} |")
    md.append("")
    conds = [c for c in COND if (c, "fp32") in sc and (c, "npu") in sc]
    if conds:
        fig, axes = plt.subplots(1, 2, figsize=(9.2, 0.5 * len(conds) + 1.5), dpi=200, sharey=True)
        y = list(range(len(conds)))[::-1]
        h = 0.38
        for ax, key, title in ((axes[0], "mean", "3클래스 평균 AP40"), (axes[1], "Pedestrian", "보행자 AP40")):
            for off, kind, color, name in ((h / 2, "npu", BLUE, "NPU INT8 (제출 시스템)"), (-h / 2, "fp32", ORANGE, "FP32 원래 모델")):
                vals = [sc[(c, kind)][key] for c in conds]
                ax.barh([v + off for v in y], vals, height=h, color=color, label=name, edgecolor="white", linewidth=0.8)
                for yi, v in zip(y, vals):
                    ax.text(v + 0.8, yi + off, f"{v:.1f}", va="center", fontsize=6.8, color=INK)
            ax.set_xlim(0, 108)
            ax.set_title(title, fontsize=9, color=INK, loc="left")
            style(ax)
        axes[0].set_yticks(y, [LABEL[c] for c in conds], fontsize=8, color=INK)
        axes[0].legend(loc="upper center", bbox_to_anchor=(1.05, -0.1), fontsize=7.5, frameon=False, ncol=2)
        fig.tight_layout()
        fig.savefig(RES / "fig_conditions_accuracy.png", bbox_inches="tight")
        plt.close(fig)

    md += ["예측한 상자 수 (점수 0.001 이상, 1,000장 합). NPU는 HailoRT의 클래스별 NMS, FP32는 numpy NMS라 낮은 점수 상자 수가 "
           "원래 다르다. 정확도 비교는 AP로 한다:", ""]
    for c in COND:
        line = []
        for kind, mf in (("FP32", SC / f"{c}_fp32_manifest.json"), ("NPU", SC / f"{c}_npu_manifest.json")):
            if mf.exists() and "detections" in (j := json.loads(mf.read_text(encoding="utf-8"))):
                line.append(f"{kind} {j['detections']:,}")
        if line:
            md.append(f"- {LABEL[c]}: " + ", ".join(line))
    md.append("")

# ── 14. speed under driving conditions ─────────────────────────────────────
sp = [(c, row(r, LOGS / f"speed_{c}_2min")) for c in COND if (r := load(LOGS / f"speed_{c}_2min"))]
if sp:
    md += ["## 14. 주행 환경을 흉내 낸 사진에서의 속도 (버퍼 프레임 30장에 같은 변형, 2분씩)", "",
           "| 조건 | 처리율 (장/초) | p50 (ms) | p99 (ms) | 최대 (ms) | 전처리 | 추론 | 후처리 |", "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for c, x in sp:
        md.append(f"| {LABEL[c]} | {x['thr']:.2f} | {x['p50']:.3f} | {x['p99']:.3f} | {x['max']:.3f} | {f(x['pre'], 3)} | {f(x['infer'], 3)} | {f(x['post'], 3)} |")
    md.append("")

# ── 15-17. CPU load with priority ──────────────────────────────────────────
LOADS = [(args.ref / "abl_a4_final_10min", "보통, 다른 프로그램 없음 (12/6, 10분)"),
         (args.ref / "load4cores_final_5min", "CPU 4코어를 같은 우선순위로 점유 (12/6, 5분)"),
         (LOGS / "load4_nice19_5min", "CPU 4코어를 낮은 우선순위(nice 19)로 점유 (5분)"),
         (LOGS / "load8_nice19_5min", "CPU 8개 작업을 낮은 우선순위로 (코어 수의 2배, 5분)"),
         (LOGS / "load4_nice19_30min", "CPU 4코어 낮은 우선순위 점유 30분")]
lr = [(name, row(r, d)) for d, name in LOADS if (r := load(d))]
if len(lr) > 2:
    md += ["## 15~17. CPU를 다른 프로그램과 나눠 쓸 때 (우선순위)", "",
           "다른 프로그램은 `python3 -c \"while True: pass\"` (코어 하나를 100% 쓰는 작업). 우리 프로세스는 기본 우선순위(nice 0) 그대로다.", "",
           "| 조건 | 처리율 (장/초) | p50 (ms) | p99 (ms) | 최대 (ms) | 최대 메모리 (MB) | 변화율 | 최고 온도 (℃) | CPU 클럭 평균 / 최저 (MHz) |",
           "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for name, x in lr:
        md.append(f"| {name} | {x['thr']:.2f} | {x['p50']:.3f} | {x['p99']:.3f} | {x['max']:.3f} | {x['mem']:.1f} | {f(x['drift'], 4)} | "
                  f"{x['temp']} | {f(x.get('mhz_mean'), 0)} / {f(x['mhz_min'], 0)} |")
    ok = lambda x: x["thr"] >= TARGETS["thr"] and x["p50"] <= TARGETS["p50"] and x["p99"] <= TARGETS["p99"] and x["mem"] <= TARGETS["mem"] and (x["drift"] is None or x["drift"] <= TARGETS["drift"])
    md += ["", "선언 목표(75장/초, p50 13.3, p99 16.7, 130 MB, 변화율 1.03) 충족: " + ", ".join(f"{n} {'충족' if ok(x) else '미달'}" for n, x in lr), ""]

r30, ro = load(LOGS / "load4_nice19_30min"), load(args.official)
if r30 and ro:
    s30, so = samples(LOGS / "load4_nice19_30min"), samples(args.official)
    fig, axes = plt.subplots(1, 3, figsize=(11.0, 3.0), dpi=200)
    ax = axes[0]
    for r, color, name in ((ro, BLUE, "공식 측정 (다른 프로그램 없음)"), (r30, ORANGE, "CPU 4코어 낮은 우선순위 점유")):
        pm = r["per_minute"]
        ax.plot([p["minute"] + 0.5 for p in pm], [p["p50"] for p in pm], color=color, lw=2, label=f"{name} p50")
        ax.plot([p["minute"] + 0.5 for p in pm], [p["p99"] for p in pm], color=color, lw=1.2, ls="--", label=f"{name} p99")
    ax.axhline(TARGETS["p99"], color=MUTED, ls=":", lw=1)
    ax.text(0.5, TARGETS["p99"], "목표 p99 16.7", color=MUTED, fontsize=7, va="bottom")
    ax.axhline(TARGETS["p50"], color=MUTED, ls=":", lw=1)
    ax.text(0.5, TARGETS["p50"], "목표 p50 13.3", color=MUTED, fontsize=7, va="bottom")
    ax.set_ylim(10, 18)
    ax.set_xlim(0, 30)
    ax.set_title("1분별 지연 (ms)", fontsize=9, color=INK, loc="left")
    ax.set_xlabel("측정 시작 후 (분)", fontsize=8, color=MUTED)
    style(ax)

    def per_min(smp, key, scale=1.0):
        by = {}
        for s in smp:
            if s.get(key):
                by.setdefault(int(float(s["t_s"]) // 60), []).append(float(s[key]) * scale)
        ks = sorted(k for k in by if k < 30)
        return [k + 0.5 for k in ks], [st.mean(by[k]) for k in ks]

    for ax, key, scale, title, lim in ((axes[1], "temp_max_c", 1.0, "Pi 온도 (℃, 1분 평균)", (35, 85)),
                                       (axes[2], "cpu_khz", 1e-3, "CPU 클럭 (MHz, 1분 평균)", (1400, 2500))):
        for smp, color, name in ((so, BLUE, "공식 측정"), (s30, ORANGE, "4코어 점유")):
            x, yv = per_min(smp, key, scale)
            ax.plot(x, yv, color=color, lw=2, label=name)
        if key == "temp_max_c":
            ax.axhline(80, color=MUTED, ls=":", lw=1)
            ax.text(30, 80, "클럭 제한 시작 80 ℃", color=MUTED, fontsize=7, ha="right", va="bottom")
        ax.set_ylim(*lim)
        ax.set_xlim(0, 30)
        ax.set_title(title, fontsize=9, color=INK, loc="left")
        ax.set_xlabel("측정 시작 후 (분)", fontsize=8, color=MUTED)
        style(ax)
    axes[0].legend(loc="upper center", bbox_to_anchor=(1.7, -0.2), fontsize=7.2, frameon=False, ncol=4)
    fig.tight_layout()
    fig.savefig(RES / "fig_load30.png", bbox_inches="tight")
    plt.close(fig)

# ── 18. speed-up trials ────────────────────────────────────────────────────
TR = [("base", "제출 시스템 그대로 (대조)"), ("core3", "프로세스를 코어 1개(3번)에"), ("core23", "프로세스를 코어 2개(2·3번)에"),
      ("cv1", "OpenCV 스레드 1개"), ("core3_cv1", "코어 1개 + OpenCV 스레드 1개"),
      ("core3_cv1_gc", "코어 1개 + OpenCV 스레드 1개 + 측정 중 GC 끔"), ("base_again", "제출 시스템 그대로 (대조, 마지막에 한 번 더)"),
      ("base2", "제출 시스템 그대로 (2차 대조)"), ("cv2t", "OpenCV 스레드 2개"), ("cv3t", "OpenCV 스레드 3개"),
      ("cv8t", "OpenCV 스레드 8개"), ("base2_again", "제출 시스템 그대로 (2차 대조, 마지막)")]
tr = [(k, name, row(r, LOGS / f"trial_{k}_3min")) for k, name in TR if (r := load(LOGS / f"trial_{k}_3min"))]
if tr:
    bases = [x for k, _, x in tr if k.startswith("base")]
    b50 = st.mean(x["p50"] for x in bases)
    md += ["## 18. 속도 개선 시험 (3분씩, 같은 세션, 제출 run.sh에 1~2줄만 더한 복사본)", "",
           "Pi의 CPU 클럭 정책 ondemand(OS 기본값)는 한 코어의 부하가 50%(up_threshold)를 넘을 때만 최고 클럭으로 올린다. "
           "제출 시스템은 일이 여러 코어에 흩어져 1.8 GHz 근처에 머문다. 프로세스를 적은 코어에 모으면 그 코어의 부하가 올라 "
           "OS가 스스로 클럭을 올리는지 본다. OS 설정은 바꾸지 않는다.", "",
           "| 변형 | 처리율 (장/초) | p50 (ms) | p99 (ms) | 최대 (ms) | 전처리 | 추론 | 후처리 | CPU 클럭 평균 (MHz) | 최고 온도 (℃) | p50 대조 대비 |",
           "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for k, name, x in tr:
        md.append(f"| {name} | {x['thr']:.2f} | {x['p50']:.3f} | {x['p99']:.3f} | {x['max']:.3f} | {f(x['pre'], 3)} | {f(x['infer'], 3)} | "
                  f"{f(x['post'], 3)} | {f(x.get('mhz_mean'), 0)} | {x['temp']} | {x['p50'] - b50:+.3f} |")
    md.append("")

# ── 19. core isolation at launch (taskset) ─────────────────────────────────
ISO = [(LOGS / "iso_core3_alone_3min", "코어 3번만 줌, 다른 프로그램 없음 (3분)"),
       (LOGS / "iso_core3_load3_5min", "코어 3번만 줌, 코어 0~2를 다른 작업 3개가 100% (5분)"),
       (LOGS / "iso_core3_load6_5min", "코어 3번만 줌, 코어 0~2에 다른 작업 6개 (5분)"),
       (LOGS / "iso_core23_load2_5min", "코어 2·3번을 줌, 코어 0·1을 다른 작업 2개가 100% (5분)"),
       (LOGS / "iso_core23_load4_5min", "코어 2·3번을 줌, 코어 0·1에 다른 작업 4개 (5분)")]
ir = [(name, row(r, d)) for d, name in ISO if (r := load(d))]
if ir:
    md += ["## 19. 인지 프로세스에 코어를 따로 줄 때 (실행할 때 taskset, 제출 코드는 그대로)", "",
           "`taskset -c 3`(또는 `2-3`) `python3 t2bench.py --run ./run.sh ...`로 하네스와 제출 run.sh를 정한 코어에만 두고, 다른 작업은 "
           "`taskset`으로 나머지 코어에 둔다. 차량에서 인지 모듈에 코어를 따로 배정하는 설정에 해당한다.", "",
           "| 조건 | 처리율 (장/초) | p50 (ms) | p99 (ms) | 최대 (ms) | 전처리 | 추론 | 후처리 | 최대 메모리 (MB) | CPU 클럭 평균 (MHz) | 최고 온도 (℃) |",
           "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for name, x in ir:
        md.append(f"| {name} | {x['thr']:.2f} | {x['p50']:.3f} | {x['p99']:.3f} | {x['max']:.3f} | {f(x['pre'], 3)} | {f(x['infer'], 3)} | "
                  f"{f(x['post'], 3)} | {x['mem']:.1f} | {f(x.get('mhz_mean'), 0)} | {x['temp']} |")
    md.append("")

# figure: CPU sharing, priority vs dedicated cores
SHARE = [(args.ref / "abl_a4_final_10min", "다른 프로그램 없음"),
         (args.ref / "load4cores_final_5min", "4코어 점유, 같은 우선순위"),
         (LOGS / "load4_nice19_5min", "4코어 점유, 낮은 우선순위"),
         (LOGS / "iso_core3_load3_5min", "코어 1개 전용 + 나머지 3코어 점유"),
         (LOGS / "iso_core23_load2_5min", "코어 2개 전용 + 나머지 2코어 점유"),
         (LOGS / "iso_core23_load4_5min", "코어 2개 전용 + 나머지에 작업 4개")]
sh = [(name, row(r)) for d, name in SHARE if (r := load(d))]
if len(sh) == len(SHARE):
    fig, axes = plt.subplots(1, 2, figsize=(9.4, 0.46 * len(sh) + 1.4), dpi=200, sharey=True)
    y = list(range(len(sh)))[::-1]
    ax = axes[0]
    ax.barh(y, [x["thr"] for _, x in sh], color=BLUE, height=0.55)
    for yi, (_, x) in zip(y, sh):
        ax.text(x["thr"] + 1.2, yi, f"{x['thr']:.1f}", va="center", fontsize=7.5, color=INK)
    ax.axvline(TARGETS["thr"], color=MUTED, ls=":", lw=1)
    ax.text(TARGETS["thr"], len(sh) - 0.45, " 목표 75 이상", color=MUTED, fontsize=7.5, va="bottom")
    ax.set_yticks(y, [n for n, _ in sh], fontsize=8, color=INK)
    ax.set_xlim(0, 100)
    ax.set_title("처리율 (장/초)", fontsize=9, color=INK, loc="left")
    style(ax)
    ax = axes[1]
    h = 0.36
    ax.barh([v + h / 2 for v in y], [x["p50"] for _, x in sh], height=h, color=BLUE, label="p50 (중앙값)")
    ax.barh([v - h / 2 for v in y], [x["p99"] for _, x in sh], height=h, color=ORANGE, label="p99 (느린 쪽 1%)")
    for yi, (_, x) in zip(y, sh):
        ax.text(x["p50"] + 0.2, yi + h / 2, f"{x['p50']:.1f}", va="center", fontsize=7, color=INK)
        ax.text(x["p99"] + 0.2, yi - h / 2, f"{x['p99']:.1f}", va="center", fontsize=7, color=INK)
    for v, name, ha in ((TARGETS["p50"], "목표 p50 13.3 ", "right"), (TARGETS["p99"], " 목표 p99 16.7", "left")):
        ax.axvline(v, color=MUTED, ls=":", lw=1)
        ax.text(v, len(sh) - 0.45, name, color=MUTED, fontsize=7, va="bottom", ha=ha)
    ax.set_xlim(0, 24)
    ax.set_title("지연 (ms)", fontsize=9, color=INK, loc="left")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.12), fontsize=7.5, frameon=False, ncol=2)
    style(ax)
    fig.tight_layout()
    fig.savefig(RES / "fig_cpu_sharing.png", bbox_inches="tight")
    plt.close(fig)

(RES / "summary.md").write_text("\n".join(md) + "\n", encoding="utf-8")
print("\n".join(md))
