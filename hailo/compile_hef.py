"""YOLO11n KITTI (1248x384) -> Hailo-10H HEF, Hailo Dataflow Compiler 5.1.0 (WSL Ubuntu 22.04).

    cd <out 폴더의 부모>   # DFC 는 로그(hailo_sdk.client.log 등)를 현재 폴더에 쓴다
    ~/hailo_dfc510/bin/python hailo/compile_hef.py \
        --onnx models/yolo11n_kitti_1248x384_fp32.onnx \
        --calib /mnt/d/hailo_work/calib_1024.npy --out /mnt/d/hailo_work/build_v1

자르는 곳과 모델 스크립트는 Hailo Model Zoo 5.1.0 의 yolov11n 설정을 그대로 따른다
(cfg/networks/yolov11n.yaml, cfg/alls/generic/yolov11n.alls, postprocess_config/yolov11n_nms_config.json).
  - 검출 헤드의 마지막 conv 6개(상자 64채널 / 클래스 3채널 x stride 8·16·32)에서 그래프를 자른다.
  - 클래스 conv 출력에 sigmoid 를 붙인다 (NPU 안에서).
  - 그 뒤의 DFL 디코딩과 NMS 는 HailoRT 가 호스트 CPU 에서 한다 (nms_postprocess meta_arch=yolov8, engine=cpu).
    대회 Q&A 기준 디코딩·NMS 는 원래 호스트에서 도는 후처리라 '폴백'이 아니다.
  - 입력은 uint8 RGB (384, 1248, 3). /255 정규화는 HEF 첫 층(normalization1)이 한다.
Model Zoo 와 다른 것은 클래스 수(3), 입력 크기(384x1248), 보정 이미지(KITTI calibration split 1024장),
NMS 기본값(conf 0.25 / iou 0.7 / 클래스당 300개; 실행 때 HailoBackend 가 다시 정한다)뿐이다.

출력 (--out):
  yolo11n_kitti.alls, yolo11n_kitti_nms_config.json   실제로 쓴 모델 스크립트와 NMS 설정 (제출용)
  yolo11n_kitti.har                                    파싱 결과 (부동소수점)
  yolo11n_kitti_quantized.har                          양자화 결과 (에뮬레이터 정확도 확인에 쓴다)
  yolo11n_kitti_h10.hef                                Pi 에 올릴 파일
  compile_info.json                                    버전·층 이름·시간·해시
"""
import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np

NET = "yolo11n_kitti"
IMG_H, IMG_W = 384, 1248
NUM_CLASSES = 3
STRIDES = (8, 16, 32)
END_NODES = [f"/model.23/cv{branch}.{i}/cv{branch}.{i}.2/Conv" for i in range(3) for branch in (2, 3)]


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def find_layer(hn: dict, onnx_node: str) -> tuple[str, dict]:
    """ONNX 노드 이름 -> HN 층 (이름에서 'yolo11n_kitti/' 앞부분을 뗀 짧은 이름, 층 정보)."""
    hits = [(name, layer) for name, layer in hn["layers"].items()
            if onnx_node in layer.get("original_names", [])]
    if len(hits) != 1:
        raise RuntimeError(f"{onnx_node}: HN 층 {len(hits)}개 ({[h[0] for h in hits]})")
    name, layer = hits[0]
    return name.split("/", 1)[-1], layer


def heads(hn: dict) -> list[dict]:
    """stride 별 (상자 conv, 클래스 conv) 층 이름과 출력 모양을 확인해 돌려준다."""
    out = []
    for i, stride in enumerate(STRIDES):
        reg, reg_layer = find_layer(hn, END_NODES[2 * i])
        cls, cls_layer = find_layer(hn, END_NODES[2 * i + 1])
        want_hw = [IMG_H // stride, IMG_W // stride]
        for name, layer, ch in ((reg, reg_layer, 64), (cls, cls_layer, NUM_CLASSES)):
            shape = layer["output_shapes"][0]           # [-1, H, W, C]
            if list(shape[1:]) != want_hw + [ch]:
                raise RuntimeError(f"{name}: 출력 {shape}, 기대 [-1, {want_hw[0]}, {want_hw[1]}, {ch}]")
        out.append({"stride": stride, "reg_layer": reg, "cls_layer": cls})
    return out


def write_configs(out: Path, head_layers: list[dict], args) -> Path:
    nms = {
        "nms_scores_th": 0.25,
        "nms_iou_th": 0.7,
        "image_dims": [IMG_H, IMG_W],                    # [높이, 너비] (DFC 5.1 hailo_postprocess.py 확인)
        "max_proposals_per_class": 300,
        "classes": NUM_CLASSES,
        "regression_length": 16,
        "background_removal": False,
        "background_removal_index": 0,
        "bbox_decoders": [{"name": f"bbox_decoder{h['reg_layer'].removeprefix('conv')}", "stride": h["stride"],
                           "reg_layer": h["reg_layer"], "cls_layer": h["cls_layer"]} for h in head_layers],
    }
    nms_path = out / f"{NET}_nms_config.json"
    nms_path.write_text(json.dumps(nms, indent=4) + "\n", encoding="utf-8")

    lines = [
        "normalization1 = normalization([0.0, 0.0, 0.0], [255.0, 255.0, 255.0])",
        *[f"change_output_activation({h['cls_layer']}, sigmoid)" for h in head_layers],
        f'nms_postprocess("{nms_path.name}", meta_arch=yolov8, engine=cpu'
        + "".join(f", {arg}" for arg in args.nms_arg) + ")",
        "allocator_param(width_splitter_defuse=disabled)",
        f"model_optimization_config(calibration, batch_size={args.batch}, calibset_size={args.calibset_size})",
    ]
    if args.opt_level is not None:
        lines.append(f"model_optimization_flavor(optimization_level={args.opt_level}, "
                     f"compression_level={args.compression_level})")
    lines += args.extra_alls
    alls_path = out / f"{NET}.alls"
    alls_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return alls_path


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--onnx", type=Path, required=True)
    ap.add_argument("--calib", type=Path, required=True, help="make_calib.py 결과 (N, 384, 1248, 3) uint8 RGB")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--calib-count", type=int, default=1024, help="optimize() 에 넘길 보정 이미지 수")
    ap.add_argument("--calibset-size", type=int, default=64, help="통계 수집에 쓸 이미지 수 (DFC 기본 64)")
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--opt-level", type=int, default=None,
                    help="model_optimization_flavor optimization_level (생략하면 DFC 기본값: GPU 유무로 정함)")
    ap.add_argument("--compression-level", type=int, default=0,
                    help="model_optimization_flavor compression_level (0: 전부 8비트 가중치, 1 이상: 일부 층 4비트)")
    ap.add_argument("--calib-float32", action="store_true", help="보정 배열을 float32 로 바꿔 넘긴다")
    ap.add_argument("--extra-alls", action="append", default=[], help="모델 스크립트에 덧붙일 줄 (여러 번 가능)")
    ap.add_argument("--nms-arg", action="append", default=[],
                    help="nms_postprocess 에 덧붙일 인자 (여러 번 가능). 예: dfl_on_nn_core=True "
                         "(상자 분포(DFL) 디코딩을 NPU 에서 하고 NMS 만 호스트에서: 출력이 64ch -> 4ch 로 준다)")
    ap.add_argument("--stop-after", choices=("parse", "optimize", "compile"), default="compile")
    ap.add_argument("--compile-only", action="store_true",
                    help="--out 에 이미 있는 양자화 HAR 에서 컴파일만 다시 한다 (양자화는 건너뜀)")
    args = ap.parse_args()

    from hailo_sdk_client import ClientRunner, __version__ as dfc_version

    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    info = {"dfc": dfc_version, "hw_arch": "hailo10h", "onnx": str(args.onnx), "onnx_sha256": sha256(args.onnx),
            "calib": str(args.calib), "calib_count": args.calib_count, "argv": sys.argv[1:], "seconds": {}}
    if args.compile_only:
        quantized = out / f"{NET}_quantized.har"
        info["compiled_from"] = {"har": quantized.name, "sha256": sha256(quantized)}
        info["alls"] = (out / f"{NET}.alls").read_text(encoding="utf-8")
        compile_and_save(ClientRunner(har=str(quantized)), out, info)
        return

    t = time.time()
    runner = ClientRunner(hw_arch="hailo10h")
    runner.translate_onnx_model(str(args.onnx), NET, start_node_names=["images"], end_node_names=END_NODES,
                                net_input_shapes={"images": [1, 3, IMG_H, IMG_W]})
    runner.save_har(str(out / f"{NET}.har"))
    head_layers = heads(runner.get_hn_dict())
    info["heads"] = head_layers
    info["seconds"]["parse"] = round(time.time() - t, 1)
    print("heads:", head_layers, flush=True)

    alls_path = write_configs(out, head_layers, args)
    runner.load_model_script(str(alls_path))
    print(alls_path.read_text(encoding="utf-8"), flush=True)
    if args.stop_after == "parse":
        (out / "compile_info.json").write_text(json.dumps(info, indent=2) + "\n", encoding="utf-8")
        return

    t = time.time()
    calib = np.load(args.calib, mmap_mode="r")[: args.calib_count]
    calib = calib.astype(np.float32) if args.calib_float32 else np.ascontiguousarray(calib)
    print(f"calib {calib.shape} {calib.dtype}", flush=True)
    runner.optimize(calib)
    runner.save_har(str(out / f"{NET}_quantized.har"))
    info["seconds"]["optimize"] = round(time.time() - t, 1)
    del calib
    (out / "compile_info.json").write_text(json.dumps(info, indent=2) + "\n", encoding="utf-8")
    if args.stop_after == "optimize":
        return
    compile_and_save(runner, out, info)


def compile_and_save(runner, out: Path, info: dict) -> None:
    t = time.time()
    hef = runner.compile()
    hef_path = out / f"{NET}_h10.hef"
    hef_path.write_bytes(hef)
    runner.save_har(str(out / f"{NET}_compiled.har"))
    info["seconds"]["compile"] = round(time.time() - t, 1)
    info["hef_sha256"] = sha256(hef_path)
    info["hef_bytes"] = hef_path.stat().st_size
    (out / "compile_info.json").write_text(json.dumps(info, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {hef_path} ({info['hef_bytes']} bytes, sha256 {info['hef_sha256'][:16]})", flush=True)


if __name__ == "__main__":
    main()
