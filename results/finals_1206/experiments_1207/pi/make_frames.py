"""Write the 30 buffer frames of a bench copy with one corruption applied (speed under conditions, 12/7).

    python3 make_frames.py <src frames dir> <dst frames dir> <cond>
"""
import sys
from pathlib import Path

import cv2

sys.path.insert(0, str(Path(__file__).resolve().parent))
import corrupt  # noqa: E402

src, dst, cond = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3]
dst.mkdir(parents=True, exist_ok=True)
for p in sorted(src.glob("*.png")):
    img = corrupt.apply(cv2.imread(str(p), cv2.IMREAD_COLOR), cond, p.stem)
    assert cv2.imwrite(str(dst / p.name), img)
print(cond, len(list(dst.glob("*.png"))), "frames")
