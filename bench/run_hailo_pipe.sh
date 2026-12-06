#!/usr/bin/env bash
# ─────────────────────────────────────────────────────────────
#  팀이 채워야 할 파일.  추론 부분만 자기 것으로 바꾸면 된다.
#
#  하네스와의 약속은 하나뿐이다. 한 단위를 처리할 때마다 아래 형식으로
#  표준출력에 한 줄 찍는다.
#
#      ITER total=<ms> [infer=<ms>] [pre=<ms>] [post=<ms>]
#
#  total 은 필수, 나머지는 선택. 키를 더 붙여도 된다(기록만 된다).
#  줄마다 반드시 flush 할 것. 안 하면 버퍼에 갇혀 하네스가 못 읽는다.
#
#  실행:  python3 t2bench.py --run ./run.sh --minutes 30 --out 결과폴더
#  하네스가 SIGTERM 을 보내면 깔끔히 끝내면 된다.
# ─────────────────────────────────────────────────────────────
set -u

# ── 영은아부탁해: 이 폴더 위치와 파이썬 (bench/.venv 가 있으면 그것을 쓴다) ──
HERE="$(cd "$(dirname "$0")" && pwd)"
export PLEASEYE_BENCH_DIR="$HERE"
PYBIN=python3
if [ -x "$HERE/.venv/bin/python3" ]; then PYBIN="$HERE/.venv/bin/python3"; fi

# -u : 파이썬 출력 버퍼링 끄기 (flush 와 함께 쓰면 확실하다)
# exec : 파이썬이 run.sh 프로세스를 그대로 이어받는다 (프로세스 하나)
exec "$PYBIN" -u - <<'PY'
import sys, time, signal

# ── 여기부터 팀 코드 ──────────────────────────────────────────
import os
from pathlib import Path

BENCH = Path(os.environ["PLEASEYE_BENCH_DIR"])
sys.path.insert(0, str(BENCH))

# 선언한 설정. 측정 중에는 바꾸지 않는다 (run.sh 해시가 env.json 에 남는다).
BACKEND   = "hailo"                                          # 파이프라인은 hailo 전용
MODEL     = BENCH / "models" / "yolo11n_kitti_h10.hef"
FRAMES    = BENCH / "frames"                                 # 카메라 버퍼 원본 프레임
FRAME_IDS = BENCH / "frames.txt"
CONF      = 0.25   # 속도 측정용 점수 임계값. 정확도 채점은 0.001 (predict_split.py)
IOU       = 0.7    # NMS IoU (예선과 같음)
MAX_DET   = 300
THREADS   = 4      # (CPU 백엔드용 값, hailo 에서는 쓰지 않음)
WARMUP    = 2      # 첫 ITER 전 워밍업 추론 (콜드 스타트에 포함됨)
LEAD_S    = 0.00005  # 다음 프레임 전처리가 NPU 예상 완료 시각보다 이만큼 늦게 끝나도록 꺼낸다
EMA       = 0.05     # NPU 시간·전처리 시간 이동 평균 가중치

import kitti_pipeline as kp
from backends import make_backend

backend = make_backend(BACKEND, MODEL, THREADS, conf=CONF, iou=IOU, max_det=MAX_DET)
ids = kp.read_ids(FRAME_IDS)
frames = kp.load_frames(FRAMES, ids)           # 디코드된 원본 프레임만 미리 올린다
slots = backend.make_slots(2)                  # 입력·출력 버퍼 두 벌 (번갈아 쓴다)
print(f"[run.sh] backend={backend.name} ({backend.version}) model={MODEL.name} "
      f"sha256={kp.file_sha256(MODEL)} frames={len(frames)} "
      f"frame_ids_sha256={kp.ids_sha256(ids)} conf={CONF} iou={IOU} max_det={MAX_DET} "
      f"pipeline=2-stage(pre||npu) lead_ms={LEAD_S * 1000:g}",
      file=sys.stderr, flush=True)
pre_s = infer_s = None
for _ in range(WARMUP):
    t0 = time.perf_counter()
    tensor = backend.prepare(frames[0])
    t1 = time.perf_counter()
    backend.infer(tensor)
    pre_s, infer_s = t1 - t0, time.perf_counter() - t1   # 페이싱 첫 추정값
# ──────────────────────────────────────────────────────────────

running = True
def _stop(sig, frm):
    global running
    running = False
signal.signal(signal.SIGTERM, _stop)
signal.signal(signal.SIGINT, _stop)

# ── 2단 파이프라인 ─────────────────────────────────────────────
# NPU 가 프레임 n 을 도는 동안 CPU 가 프레임 n+1 을 꺼내 전처리하고 곧바로 NPU 에 넘긴 뒤,
# 프레임 n 의 결과를 받아 후처리하고 ITER 를 찍는다. 동시에 처리 중인 프레임은 최대 2장.
# 다음 프레임은 "NPU 가 지금 프레임을 끝낼 예상 시각 - 예상 전처리 시간"에 꺼낸다. 카메라가
# 처리 속도에 맞춰 프레임을 내놓는 것과 같아서 프레임이 NPU 를 기다리며 쌓이지 않는다.
# total 은 각 프레임을 꺼낸 시점부터 그 프레임의 후처리 끝까지다 (직렬 버전과 같은 정의).
def finish(job):
    """진행 중인 프레임의 NPU 결과를 받아 후처리하고 ITER 한 줄을 찍는다. NPU 시간을 돌려준다."""
    slot, t_start, t_pre, shape, npu_start = job
    out = backend.wait(slot)
    t0 = time.perf_counter()
    det = backend.detect(out, shape, CONF, IOU, MAX_DET)
    t_end = time.perf_counter()
    t_total = (t_end - t_start) * 1000
    t_infer = (slot.t_done - slot.t_submit) * 1000       # NPU 에 넘긴 때부터 끝난 때까지
    t_post = (t_end - t0) * 1000
    print(f"ITER total={t_total:.3f} pre={t_pre:.3f} "
          f"infer={t_infer:.3f} post={t_post:.3f} det={len(det)}", flush=True)
    return slot.t_done - npu_start                         # NPU 가 이 프레임만 돈 시간

n = 0
inflight = None            # (slot, t_start, pre_ms, frame.shape, NPU 가 이 프레임을 시작한 시각)
while running:
    slot = slots[n % 2]
    if inflight is not None:
        expect_done = inflight[4] + infer_s               # 진행 중 프레임의 예상 완료 시각
        delay = expect_done - pre_s + LEAD_S - time.perf_counter()
        if delay > 0:
            time.sleep(delay)
    t_start = time.perf_counter()
    frame = frames[n % len(frames)]   # 카메라 버퍼에서 프레임을 꺼내는 시점 = total 시작

    # ── 전처리 (letterbox, RGB → NPU 입력 버퍼에 바로) ────────────
    t0 = time.perf_counter()
    backend.prepare_into(frame, slot)
    t_pre_s = time.perf_counter() - t0

    # ── 추론 시작 (앞 프레임이 아직 돌고 있으면 HailoRT 대기열에서 그 뒤를 잇는다) ──
    backend.submit(slot)

    # ── 앞 프레임 마무리: NPU 결과 받기 → 후처리 (NMS 결과 → 원본 좌표) → ITER ──────
    if inflight is not None:
        busy = finish(inflight)
        infer_s += EMA * (busy - infer_s)
        npu_start = max(slot.t_submit, inflight[0].t_done)   # 이 프레임이 NPU 에서 시작한 시각
    else:
        npu_start = slot.t_submit
    pre_s += EMA * (t_pre_s - pre_s)
    inflight = (slot, t_start, t_pre_s * 1000, frame.shape, npu_start)
    n += 1

if inflight is not None:      # SIGTERM 뒤: 마지막 프레임까지 마무리하고 끝낸다
    finish(inflight)

# 품질 수치를 같이 남기고 싶으면(선택). 평가에는 제출한 검증 세트를 쓴다.
# print("QUALITY mAP=0.5769", flush=True)
PY
