#!/usr/bin/env bash
# Pi: 12/7 experiment 19, after run_1207b.sh prints "1207b DONE" (not official runs; --label test, warm).
# Core isolation set at launch with taskset: the harness and the submitted run.sh (unchanged ~/bench) get core 3,
# the other programs are pinned to cores 0-2. Nothing in ~/bench changes; this is a deployment setting.
#   setsid nohup bash ~/exp/c1207/run_1207c.sh > ~/exp/c1207/run_1207c.console.log 2>&1 < /dev/null &
set -u
EXP=~/exp
LOGS=$EXP/logs
P=$EXP/progress.log
note() { echo "$(date '+%F %T') $*" | tee -a "$P"; }
harness_on() {  # harness_on <cpu list> <out name> <minutes> [pause after, s]
  note "start $2 (~/bench on cores $1, $3 min)"
  (cd ~/bench && taskset -c "$1" python3 ~/t2bench.py --run ./run.sh --minutes "$3" --out "$LOGS/$2" --team 영은아부탁해 --label test \
     > "$LOGS/$2.console.log" 2>&1 < /dev/null)
  note "end   $2 exit $? | $(grep -E '처리율|지연 p50|피크 메모리|최고 온도' "$LOGS/$2.console.log" | tr -s ' ' | paste -sd'|')"
  sleep "${4:-60}"
}
burners_on() {  # burners_on <count> <cpu list>  (own process group, so the harness does not count them)
  BURN=()
  for i in $(seq "$1"); do setsid taskset -c "$2" python3 -c "while True: pass" & BURN+=($!); done
  note "started $1 CPU burners on cores $2"
}
burners_stop() { kill "${BURN[@]}" 2>/dev/null; wait "${BURN[@]}" 2>/dev/null; pkill -f "while True: pass"; note "stopped CPU burners ($(pgrep -fc "while True: pass") left)"; }
until grep -q "1207b DONE" "$P"; do sleep 60; done
sleep 60
export XDG_RUNTIME_DIR="${XDG_RUNTIME_DIR:-/run/user/$(id -u)}"
systemctl --user stop pipewire pipewire-pulse wireplumber 2>/dev/null

# 19o. the submitted system alone on core 3 (reference for the isolation runs)
harness_on 3 iso_core3_alone_3min 3 45
# 19a. three programs keep cores 0-2 at 100%, the perception process has core 3
burners_on 3 0-2
harness_on 3 iso_core3_load3_5min 5 0
burners_stop
sleep 60
# 19b. six programs crowd cores 0-2 (twice their count), the perception process has core 3
burners_on 6 0-2
harness_on 3 iso_core3_load6_5min 5 0
burners_stop
note "1207c DONE"
