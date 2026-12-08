#!/bin/bash
# Re-score the 12/7 image-condition predictions with the submitted eval/ scorer and compare to scores/*.json.
#   bash rescore_conditions.sh <unzipped submission eval/ dir> <preds root> <experiments_1207/scores dir>
# <preds root> holds preds_pc/cond_<c>_fp32 and preds_pi/cond_<c>_npu (clean NPU = preds_pi/eval_val_1207),
# as copied from the Pi on 12/7 (kept on the work PC, not in git: about 14,000 small txt files).
set -e
EVAL=$1; PREDS=$2; SCORES=$3; OUT=$(mktemp -d)
cd "$EVAL"
for c in clean bright dark jpeg noise fog blur; do
  for k in fp32 npu; do
    if [ $k = fp32 ]; then P="$PREDS/preds_pc/cond_${c}_fp32"; elif [ $c = clean ]; then P="$PREDS/preds_pi/eval_val_1207"; else P="$PREDS/preds_pi/cond_${c}_npu"; fi
    python scripts/evaluate_kitti.py --kitti-root kitti --split eval_val.txt --predictions "$P" --output "$OUT/${c}_${k}.json" > /dev/null
    python -c "import json,sys;a=json.load(open(sys.argv[1],encoding='utf-8'));b=json.load(open(sys.argv[2],encoding='utf-8'));print(sys.argv[3], round(a['mean_ap40_moderate'],4), round(b['mean_ap40_moderate'],4), 'SAME' if a['mean_ap40_moderate']==b['mean_ap40_moderate'] and a['class_ap40_moderate']==b['class_ap40_moderate'] else 'DIFF')" "$OUT/${c}_${k}.json" "$SCORES/${c}_${k}.json" "${c}_${k}"
  done
done
