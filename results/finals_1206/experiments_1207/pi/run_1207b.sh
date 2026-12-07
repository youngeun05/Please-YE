#!/usr/bin/env bash
# Pi: 12/7 speed-up trials, started after run_1207.sh prints "1207 DONE" (not official runs; --label test, warm).
# Each variant is a copy of the submitted ~/bench with one or two added lines in run.sh (make_variant.py).
#   setsid nohup bash ~/exp/c1207/run_1207b.sh > ~/exp/c1207/run_1207b.console.log 2>&1 < /dev/null &
set -u
EXP=~/exp
C=$EXP/c1207
LOGS=$EXP/logs
P=$EXP/progress.log
note() { echo "$(date '+%F %T') $*" | tee -a "$P"; }
harness() {  # harness <dir with run.sh> <out name> <minutes> [pause after, s]
  note "start $2 ($1, $3 min)"
  (cd "$1" && python3 ~/t2bench.py --run ./run.sh --minutes "$3" --out "$LOGS/$2" --team 영은아부탁해 --label test \
     > "$LOGS/$2.console.log" 2>&1 < /dev/null)
  note "end   $2 exit $? | $(grep -E '처리율|지연 p50|피크 메모리|최고 온도' "$LOGS/$2.console.log" | tr -s ' ' | paste -sd'|')"
  sleep "${4:-60}"
}
variant() {  # variant <name> [make_variant options]
  local D="$EXP/v_$1"; shift
  rm -rf "$D"; mkdir -p "$D/models"
  cp ~/bench/kitti_pipeline.py ~/bench/backends.py ~/bench/frames.txt "$D/"
  cp -r ~/bench/frames "$D/frames"
  cp ~/bench/models/yolo11n_kitti_h10.hef "$D/models/"
  ln -s /home/pleaseye/bench/.venv "$D/.venv"
  python3 "$C/make_variant.py" ~/bench/run.sh "$D/run.sh" "$@" >> "$P" 2>&1
}
until grep -q "1207 DONE" "$P"; do sleep 60; done
sleep 120
export XDG_RUNTIME_DIR="${XDG_RUNTIME_DIR:-/run/user/$(id -u)}"
systemctl --user stop pipewire pipewire-pulse wireplumber 2>/dev/null

# 18. speed-up trials, 3 min each, same session: control, one core, two cores, cv2 1 thread, combinations
variant base
variant core3 --affinity 3
variant core23 --affinity 2,3
variant cv1 --cv2-threads 1
variant core3_cv1 --affinity 3 --cv2-threads 1
variant core3_cv1_gc --affinity 3 --cv2-threads 1 --gc-off
for v in base core3 core23 cv1 core3_cv1 core3_cv1_gc base; do
  n=$v; [ -e "$LOGS/trial_${v}_3min" ] && n=${v}_again
  harness "$EXP/v_$v" "trial_${n}_3min" 3 45
done
note "1207b DONE"
