#!/usr/bin/env bash
# Pi: extra report experiments of 2026-12-06, after run_all.sh (not official runs; --label test, warm cache).
# ~/bench (the submitted system) is only read. Variants live in ~/exp/a5 (2-stage pipeline) and ~/exp/a6 (conf 0.001).
#   setsid nohup bash ~/exp/run_extra.sh > ~/exp/run_extra.console.log 2>&1 < /dev/null &
set -u
EXP=~/exp
LOGS=$EXP/logs
P=$EXP/progress.log
HEF=~/bench/models/yolo11n_kitti_h10.hef
note() { echo "$(date '+%F %T') $*" | tee -a "$P"; }
harness() {  # harness <dir with run.sh> <out name> <minutes> [pause after, s]
  note "start $2 ($1, $3 min)"
  (cd "$1" && python3 ~/t2bench.py --run ./run.sh --minutes "$3" --out "$LOGS/$2" --team 영은아부탁해 --label test \
     > "$LOGS/$2.console.log" 2>&1 < /dev/null)
  note "end   $2 exit $? | $(grep -E '처리율|지연 p50|피크 메모리|콜드 스타트' "$LOGS/$2.console.log" | tr -s ' ' | paste -sd'|')"
  sleep "${4:-60}"
}
pmic_start() {  # Pi 5 PMIC rail readings once a second -> $LOGS/<name>.pmic.txt
  (while :; do echo "T $(date +%s.%N)"; vcgencmd pmic_read_adc; sleep 1; done) > "$LOGS/$1.pmic.txt" 2>&1 &
  PM=$!
}
pmic_stop() { kill "$PM" 2>/dev/null; wait "$PM" 2>/dev/null; }
export XDG_RUNTIME_DIR="${XDG_RUNTIME_DIR:-/run/user/$(id -u)}"
systemctl --user stop pipewire pipewire-pulse wireplumber 2>/dev/null
note "extra: audio services: $(systemctl --user is-active pipewire pipewire-pulse wireplumber 2>&1 | paste -sd' ')"

# 6. improvement candidate: 2-stage pipeline (CPU prepares frame n+1 while the NPU runs frame n) on the final system
harness "$EXP/a5" abl_a5_final_pipe_10min 10

# 7. the accuracy-scoring threshold (conf 0.001) on the final one-frame-at-a-time system
harness "$EXP/a6" conf0001_final_5min 5

# 8. the NPU alone (hailortcli, no Python pre/post), batch 1/2/4/8, 20 s each
for b in 1 2 4 8; do
  note "start hailortcli batch $b"
  timeout 120 hailortcli run "$HEF" --batch-size "$b" -t 20 --measure-latency --measure-overall-latency \
    > "$LOGS/hailortcli_b$b.txt" 2>&1
  note "end   hailortcli batch $b exit $? | $(grep -iE 'fps|latency' "$LOGS/hailortcli_b$b.txt" | tr -s ' ' | paste -sd'|')"
  sleep 15
done
note "start hailortcli power probe"
timeout 60 hailortcli run "$HEF" -t 10 --measure-power > "$LOGS/hailortcli_power.txt" 2>&1
note "end   hailortcli power probe exit $? | $(grep -iE 'power|error|not supported' "$LOGS/hailortcli_power.txt" | tr -s ' ' | head -4 | paste -sd'|')"
sleep 30

# 9. board power from the Pi PMIC: idle 3 min, one-at-a-time 3 min, pipeline 3 min
pmic_start power_idle_3min
note "start power idle (3 min)"
sleep 180
pmic_stop
note "end   power idle"
pmic_start power_sync_3min
harness ~/bench power_sync_3min 3 0
pmic_stop
sleep 60
pmic_start power_pipe_3min
harness "$EXP/a5" power_pipe_3min 3 0
pmic_stop
sleep 60

# 10. worst case: four other programs keep all four CPU cores busy
note "start 4 CPU burners"
BURN=()
for i in 1 2 3 4; do python3 -c "while True: pass" & BURN+=($!); done
harness ~/bench load4cores_final_5min 5 0
kill "${BURN[@]}" 2>/dev/null
note "stopped CPU burners"
note "EXTRA DONE"
