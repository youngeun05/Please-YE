#!/usr/bin/env bash
# Pi: report experiments of 2026-12-06, run one after another (not official runs; --label test, warm cache).
# ~/bench (the submitted system) is only read. Everything is written under ~/exp.
#   setsid nohup bash ~/exp/run_all.sh > ~/exp/run_all.console.log 2>&1 < /dev/null &
set -u
EXP=~/exp
LOGS=$EXP/logs
mkdir -p "$LOGS"
P=$EXP/progress.log
note() { echo "$(date '+%F %T') $*" | tee -a "$P"; }
harness() {  # harness <dir with run.sh> <out name> <minutes>
  note "start $2 ($1, $3 min)"
  (cd "$1" && python3 ~/t2bench.py --run ./run.sh --minutes "$3" --out "$LOGS/$2" --team 영은아부탁해 --label test \
     > "$LOGS/$2.console.log" 2>&1 < /dev/null)
  note "end   $2 exit $? | $(grep -E '처리율|지연 p50|피크 메모리|콜드 스타트' "$LOGS/$2.console.log" | tr -s ' ' | paste -sd'|')"
  sleep 60
}
export XDG_RUNTIME_DIR="${XDG_RUNTIME_DIR:-/run/user/$(id -u)}"
systemctl --user stop pipewire pipewire-pulse wireplumber 2>/dev/null
note "audio services: $(systemctl --user is-active pipewire pipewire-pulse wireplumber 2>&1 | paste -sd' ')"

# 1. contribution of each change, same harness, 10 min each
harness "$EXP/a0" abl_a0_1127system_10min 10
harness "$EXP/a1" abl_a1_cvt_10min 10
harness "$EXP/a2" abl_a2_cvt_headless_10min 10
harness "$EXP/a3" abl_a3_nhcw_oldhef_10min 10
harness ~/bench abl_a4_final_10min 10

# 2. per-image latency on the 1,000 eval_val images
note "start diverse_latency"
~/bench/.venv/bin/python3 -u "$EXP/diverse_latency.py" "$LOGS/diverse_latency_eval_val.csv" > "$LOGS/diverse_latency.console.log" 2>&1
note "end   diverse_latency exit $?"
sleep 60

# 3. two other programs keep two CPU cores busy during a 10-min run
note "start 2 CPU burners"
python3 -c "while True: pass" & B1=$!
python3 -c "while True: pass" & B2=$!
harness ~/bench load2cores_final_10min 10
kill $B1 $B2 2>/dev/null
note "stopped CPU burners"

# 4. simulated cold start, 5 rounds + 1 warm
note "start cold_sim_repeat"
(cd ~ && ROUNDS=5 OUT="$LOGS" python3 -u "$EXP/cold_sim_repeat.py" > "$LOGS/cold_sim_repeat.console.log" 2>&1)
note "end   cold_sim_repeat exit $?"
sleep 60

# 5. 60-minute continuous run
harness ~/bench final_60min 60
note "ALL DONE"
