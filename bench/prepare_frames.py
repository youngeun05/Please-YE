"""카메라 버퍼로 쓸 원본 프레임을 bench/frames/ 로 복사하고 해시를 남긴다 (한 번만 실행).

    python3 prepare_frames.py --images ~/kitti/training/image_2

frames.txt 의 id 를 그대로 쓴다. 프레임 수와 목록은 선언서 2절 「한 처리 단위의 정의」에 적고,
선언 뒤에는 바꾸지 않는다 (피크 메모리에 들어가므로 바꾸면 시나리오가 바뀐다).
"""
from __future__ import annotations

import argparse
import shutil
from pathlib import Path

import kitti_pipeline as kp

HERE = Path(__file__).resolve().parent


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--images", type=Path, required=True, help="KITTI training/image_2 폴더")
    args = parser.parse_args()
    ids = kp.read_ids(HERE / "frames.txt")
    out = HERE / "frames"
    out.mkdir(exist_ok=True)
    lines = []
    for sample_id in ids:
        src = args.images / f"{sample_id}.png"
        dst = out / src.name
        shutil.copy2(src, dst)
        lines.append(f"{kp.file_sha256(dst)}  frames/{src.name}\n")
    # newline="\n": Windows 에서 만들어도 LF 로 써야 Pi 의 `sha256sum -c frames.sha256` 가 읽는다
    (HERE / "frames.sha256").write_text("".join(lines), encoding="utf-8", newline="\n")
    print(f"{len(ids)}장 복사, frames.sha256 기록 (목록 해시 {kp.ids_sha256(ids)})")


if __name__ == "__main__":
    main()
