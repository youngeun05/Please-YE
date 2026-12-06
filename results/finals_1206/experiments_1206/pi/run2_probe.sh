#!/usr/bin/env bash
# Pi: the NPU alone with hailortcli run2 (Hailo-10H does not support "hailortcli run"; run_extra.sh step 8 failed with
# 'The "run" command is not supported for this device type! Use "run2" instead.'). Random input, no Python.
#   full_async = HailoRT with its host-side steps (format change, NMS); raw_async = the device streams only.
#   bash ~/exp/run2_probe.sh
set -u
LOGS=~/exp/logs
P=~/exp/progress.log
HEF=~/bench/models/yolo11n_kitti_h10.hef
note() { echo "$(date '+%F %T') $*" | tee -a "$P"; }
one() {  # one <out name> <seconds> <run2 options...> -- <set-net options...>
  local name=$1 sec=$2; shift 2
  local pre=() post=()
  while [ $# -gt 0 ] && [ "$1" != "--" ]; do pre+=("$1"); shift; done
  [ $# -gt 0 ] && shift
  post=("$@")
  note "start $name"
  timeout $((sec + 60)) hailortcli run2 -t "$sec" "${pre[@]}" -j "$LOGS/$name.json" set-net "$HEF" "${post[@]}" \
    > "$LOGS/$name.txt" 2>&1
  note "end   $name exit $? | $(tr '\r' '\n' < "$LOGS/$name.txt" | grep -iE 'fps|latency|power|temp|error' | tail -4 | tr -s ' ' | paste -sd'|')"
  sleep 10
}
for b in 1 2 4 8; do
  one "hailortcli2_full_b$b" 20 -m full_async --measure-latency --measure-overall-latency -- --batch-size "$b"
done
one hailortcli2_raw_b1 20 -m raw_async --measure-latency -- --batch-size 1
one hailortcli2_power 15 -m full_async --measure-power -- --batch-size 1
one hailortcli2_temp 15 -m full_async --measure-temp -- --batch-size 1
note "RUN2 DONE"
