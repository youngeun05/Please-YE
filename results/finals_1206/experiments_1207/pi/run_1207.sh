#!/usr/bin/env bash
# Pi: report experiments of 2026-12-07 (not official runs; --label test, warm cache).
# ~/bench (the submitted system) is only read. Copies with changed frames live in ~/exp/s_<cond>.
#   setsid nohup bash ~/exp/c1207/run_1207.sh > ~/exp/c1207/run_1207.console.log 2>&1 < /dev/null &
set -u
EXP=~/exp
C=$EXP/c1207
LOGS=$EXP/logs
P=$EXP/progress.log
PY=~/bench/.venv/bin/python3
HEF=~/bench/models/yolo11n_kitti_h10.hef
CONDS="dark bright noise blur fog jpeg"
note() { echo "$(date '+%F %T') $*" | tee -a "$P"; }
harness() {  # harness <dir with run.sh> <out name> <minutes> [pause after, s]
  note "start $2 ($1, $3 min)"
  (cd "$1" && python3 ~/t2bench.py --run ./run.sh --minutes "$3" --out "$LOGS/$2" --team 영은아부탁해 --label test \
     > "$LOGS/$2.console.log" 2>&1 < /dev/null)
  note "end   $2 exit $? | $(grep -E '처리율|지연 p50|피크 메모리|최고 온도' "$LOGS/$2.console.log" | tr -s ' ' | paste -sd'|')"
  sleep "${4:-60}"
}
burners_start() {  # burners_start <count> <nice>
  BURN=()
  for i in $(seq "$1"); do nice -n "$2" python3 -c "while True: pass" & BURN+=($!); done
  note "started $1 CPU burners at nice $2"
}
burners_stop() { kill "${BURN[@]}" 2>/dev/null; wait "${BURN[@]}" 2>/dev/null; note "stopped CPU burners"; }
export XDG_RUNTIME_DIR="${XDG_RUNTIME_DIR:-/run/user/$(id -u)}"
systemctl --user stop pipewire pipewire-pulse wireplumber 2>/dev/null
note "1207: audio services: $(systemctl --user is-active pipewire pipewire-pulse wireplumber 2>&1 | paste -sd' ')"
mkdir -p "$EXP/preds"

# 12. NPU output repeatability: eval_val predictions again with the submitted code and HEF, compared byte for byte
note "start repeat_eval_val_1207"
(cd "$EXP" && $PY ~/bench/predict_split.py --backend hailo --model "$HEF" --images ~/kitti/training/image_2 \
   --split ~/splits/eval_val.txt --out "$EXP/preds/eval_val_1207" > "$LOGS/repeat_eval_val_1207.log" 2>&1)
note "end   repeat_eval_val_1207 exit $? | vs ~/bench/preds/eval_val_final: $(diff -rq -x manifest.json "$EXP/preds/eval_val_1207" ~/bench/preds/eval_val_final | wc -l) differing | vs zip eval/predictions: $(diff -rq -x manifest.json "$EXP/preds/eval_val_1207" "$EXP/zipcheck_1207/unz/eval/predictions" | wc -l) differing"
sleep 20

# 13. accuracy under driving conditions (eval_val, conf 0.001, NPU); scored on the PC
for c in $CONDS; do
  note "start acc_$c"
  (cd "$EXP" && $PY "$C/corrupt_predict.py" --bench ~/bench --backend hailo --model "$HEF" --images ~/kitti/training/image_2 \
     --split ~/splits/eval_val.txt --cond "$c" --out "$EXP/preds/cond_${c}_npu" > "$LOGS/acc_$c.log" 2>&1)
  note "end   acc_$c exit $? | $(tail -1 "$LOGS/acc_$c.log")"
done
sleep 30

# 14. speed under driving conditions: bench copies whose 30 buffer frames carry the condition, 2 min each
for c in clean $CONDS; do
  D="$EXP/s_$c"
  rm -rf "$D"; mkdir -p "$D/models"
  cp ~/bench/run.sh ~/bench/kitti_pipeline.py ~/bench/backends.py ~/bench/frames.txt "$D/"
  cp "$HEF" "$D/models/"
  ln -s /home/pleaseye/bench/.venv "$D/.venv"
  $PY "$C/make_frames.py" ~/bench/frames "$D/frames" "$c" >> "$P" 2>&1
  harness "$D" speed_${c}_2min 2 45
done

# 15. four CPU burners at the lowest priority (nice 19): a perception process with priority over background work
burners_start 4 19
harness ~/bench load4_nice19_5min 5 0
burners_stop
sleep 60

# 16. eight CPU burners at nice 19 (twice the core count)
burners_start 8 19
harness ~/bench load8_nice19_5min 5 0
burners_stop
sleep 90

# 17. 30 minutes with four nice-19 CPU burners: all cores busy the whole time (heat, clock, drift under load)
burners_start 4 19
harness ~/bench load4_nice19_30min 30 0
burners_stop
note "1207 DONE"
