#!/bin/bash
# Rebuild the submitted HEF from the prelim FP32 ONNX in a fresh folder (WSL Ubuntu 22.04, Hailo DFC 5.1.0 venv).
#   bash repro_hef.sh <repo root> <calib .npy made by hailo/make_calib.py> <empty output dir>
# Step 1 (Windows, repo .venv):  python -I hailo/make_calib.py --kitti <KITTI root> --out <dir>/calib_1024.npy
# Then compare with the original build folders:  python compare_har.py <original build dir> <rebuilt build dir>
set -e
REPO=$1; CALIB=$2; R=$3
PY=~/hailo_dfc510/bin/python
mkdir -p "$R"; cd "$R"
export CUDA_VISIBLE_DEVICES=0
"$PY" "$REPO/hailo/compile_hef.py" --onnx "$REPO/models/yolo11n_kitti_1248x384_fp32.onnx" \
    --calib "$CALIB" --out "$R/build_l1" --opt-level 1 > "$R/step2_stdout.log" 2>&1
CUDA_VISIBLE_DEVICES="" "$PY" "$REPO/hailo/compile_variant.py" --src "$R/build_l1" --out "$R/build_l1_optmax" \
    --extra "performance_param(compiler_optimization_level=max)" > "$R/step3_stdout.log" 2>&1
sha256sum "$R/build_l1/yolo11n_kitti_quantized.har" "$R/build_l1/yolo11n_kitti_h10.hef" "$R/build_l1_optmax/yolo11n_kitti_h10.hef"
