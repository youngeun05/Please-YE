#!/usr/bin/env bash
# Pi: NPU-alone throughput with hailortcli run2, batch 1/2/4/8 (no latency measurement, so frames overlap).
# With --measure-latency, run2 sends frames one at a time and prints no FPS (run2_probe.sh), so this is separate.
#   bash ~/exp/run2_fps.sh
set -u
LOGS=~/exp/logs
P=~/exp/progress.log
HEF=~/bench/models/yolo11n_kitti_h10.hef
note() { echo "$(date '+%F %T') $*" | tee -a "$P"; }
for b in 1 2 4 8; do
  name=hailortcli2_fps_b$b
  note "start $name"
  timeout 80 hailortcli run2 -t 15 -m full_async --measure-temp -j "$LOGS/$name.json" set-net "$HEF" --batch-size "$b" \
    > "$LOGS/$name.txt" 2>&1
  note "end   $name exit $? | $(tr '\r' '\n' < "$LOGS/$name.txt" | grep -iE 'fps:|error' | tail -1 | tr -s ' ')"
  sleep 10
done
note "RUN2 FPS DONE"
