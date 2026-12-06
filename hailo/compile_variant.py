"""WSL/DFC: recompile the already-quantized HAR with extra allocation commands (compile only).

The quantized weights are reused as they are, so accuracy cannot change; only the placement on the chip
(number of contexts, latency) does. Same flow as Hailo Model Zoo's compile step: load the quantized HAR,
load the full model script (the original .alls plus the extra lines), compile.

본선 최종 HEF (2026-11-28): build_l1 의 양자화 HAR 을 컴파일 최적화 수준 max 로 다시 컴파일한 것 (약 35분).
컨텍스트 5 -> 4, Pi 추론 9.6 -> 9.1 ms, eval_val 예측 파일 1,000개가 build_l1 HEF 와 바이트 단위로 같다.
기록은 hailo/build_l1_optmax/ (compile_info.json, 실제로 쓴 .alls, 컴파일 로그).

    CUDA_VISIBLE_DEVICES="" ~/hailo_dfc510/bin/python hailo/compile_variant.py --src /mnt/d/hailo_work/build_l1 \
        --out /mnt/d/hailo_work/build_l1_optmax --extra "performance_param(compiler_optimization_level=max)"

시험해 보고 쓰지 않은 것: resources_param(objective=min_latency) (분할이 같음),
performance_param(optimize_for_batch=1) (내부 매개변수, 컴파일러가 BackendAllocatorException 으로 멈춤).
"""
import argparse
import hashlib
import json
import shutil
import time
from pathlib import Path

NET = "yolo11n_kitti"


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", type=Path, required=True, help="양자화 HAR 과 .alls, NMS 설정이 있는 build 폴더")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--extra", action="append", default=[], help="모델 스크립트에 덧붙일 줄 (여러 번 가능)")
    args = ap.parse_args()

    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=False)
    for name in (f"{NET}_quantized.har", f"{NET}_nms_config.json"):
        shutil.copy2(args.src / name, out / name)
    alls = (args.src / f"{NET}.alls").read_text(encoding="utf-8").rstrip("\n") + "\n" + "\n".join(args.extra) + "\n"
    (out / f"{NET}.alls").write_text(alls, encoding="utf-8")
    print(alls, flush=True)

    import os
    os.chdir(out)                                   # nms_postprocess path and DFC logs are relative to here
    from hailo_sdk_client import ClientRunner, __version__ as dfc_version

    quantized = out / f"{NET}_quantized.har"
    info = {"dfc": dfc_version, "hw_arch": "hailo10h", "compiled_from": {"har": str(args.src / quantized.name),
            "sha256": sha256(quantized)}, "alls": alls, "extra": args.extra, "seconds": {}}
    runner = ClientRunner(har=str(quantized))
    runner.load_model_script(alls)
    t = time.time()
    hef = runner.compile()
    hef_path = out / f"{NET}_h10.hef"
    hef_path.write_bytes(hef)
    runner.save_har(str(out / f"{NET}_compiled.har"))
    info["seconds"]["compile"] = round(time.time() - t, 1)
    info["hef_sha256"] = sha256(hef_path)
    info["hef_bytes"] = hef_path.stat().st_size
    (out / "compile_info.json").write_text(json.dumps(info, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {hef_path} ({info['hef_bytes']} bytes, sha256 {info['hef_sha256'][:16]}), "
          f"{info['seconds']['compile']} s", flush=True)


if __name__ == "__main__":
    main()
