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
BACKEND   = "hailo"                                          # cpu | hailo
MODEL     = BENCH / "models" / "yolo11n_kitti_h10.hef"
FRAMES    = BENCH / "frames"                                 # 카메라 버퍼 원본 프레임
FRAME_IDS = BENCH / "frames.txt"
CONF      = 0.25   # 속도 측정용 점수 임계값. 정확도 채점은 0.001 (predict_split.py)
IOU       = 0.7    # NMS IoU (예선과 같음)
MAX_DET   = 300
THREADS   = 4      # ONNX Runtime 스레드 (Pi 5 코어 4개)
WARMUP    = 2      # 첫 ITER 전 워밍업 추론 (콜드 스타트에 포함됨)

import kitti_pipeline as kp
from backends import make_backend

backend = make_backend(BACKEND, MODEL, THREADS, conf=CONF, iou=IOU, max_det=MAX_DET)
ids = kp.read_ids(FRAME_IDS)
frames = kp.load_frames(FRAMES, ids)           # 디코드된 원본 프레임만 미리 올린다
print(f"[run.sh] backend={backend.name} ({backend.version}) model={MODEL.name} "
      f"sha256={kp.file_sha256(MODEL)} frames={len(frames)} "
      f"frame_ids_sha256={kp.ids_sha256(ids)} conf={CONF} iou={IOU} max_det={MAX_DET}",
      file=sys.stderr, flush=True)
for _ in range(WARMUP):
    backend.infer(backend.prepare(frames[0]))
# ──────────────────────────────────────────────────────────────

running = True
def _stop(sig, frm):
    global running
    running = False
signal.signal(signal.SIGTERM, _stop)
signal.signal(signal.SIGINT, _stop)

n = 0
while running:
    t_start = time.perf_counter()
    frame = frames[n % len(frames)]   # 카메라 버퍼에서 프레임을 꺼내는 시점 = total 시작

    # ── 전처리 (letterbox, RGB, 정규화) ─────────────────────────
    t0 = time.perf_counter()
    tensor = backend.prepare(frame)
    t_pre = (time.perf_counter() - t0) * 1000

    # ── 추론 ─────────────────────────────────────────────────
    t0 = time.perf_counter()
    out = backend.infer(tensor)
    t_infer = (time.perf_counter() - t0) * 1000

    # ── 후처리 (NMS, 원본 좌표 복원) ────────────────────────────
    t0 = time.perf_counter()
    det = backend.detect(out, frame.shape, CONF, IOU, MAX_DET)
    t_post = (time.perf_counter() - t0) * 1000

    t_total = (time.perf_counter() - t_start) * 1000
    n += 1

    print(f"ITER total={t_total:.3f} pre={t_pre:.3f} "
          f"infer={t_infer:.3f} post={t_post:.3f} det={len(det)}", flush=True)

# 품질 수치를 같이 남기고 싶으면(선택). 평가에는 제출한 검증 세트를 쓴다.
# print("QUALITY mAP=0.5769", flush=True)
PY
