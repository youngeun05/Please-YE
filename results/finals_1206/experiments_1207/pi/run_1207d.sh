#!/usr/bin/env bash
# Pi: 12/7 speed-up trials part 2 (OpenCV thread count), started after run_1207c.sh prints "1207c DONE" (not official runs; --label test, warm).
# Each variant is a copy of the submitted ~/bench with one or two added lines in run.sh (make_variant.py).
#   setsid nohup bash ~/exp/c1207/run_1207d.sh > ~/exp/c1207/run_1207d.console.log 2>&1 < /dev/null &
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
until grep -q "1207c DONE" "$P"; do sleep 60; done
sleep 60
export XDG_RUNTIME_DIR="${XDG_RUNTIME_DIR:-/run/user/$(id -u)}"
systemctl --user stop pipewire pipewire-pulse wireplumber 2>/dev/null

# 20. OpenCV worker threads (default 4 on the Pi 5): 2, 3 and 8, 3 min each, with the control before and after
variant base2
variant cv2t --cv2-threads 2
variant cv3t --cv2-threads 3
variant cv8t --cv2-threads 8
for v in base2 cv2t cv3t cv8t base2; do
  n=$v; [ -e "$LOGS/trial_${v}_3min" ] && n=${v}_again
  harness "$EXP/v_$v" "trial_${n}_3min" 3 45
done
note "1207d DONE"
