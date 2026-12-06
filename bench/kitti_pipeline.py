"""영은아부탁해 본선 공용 파이프라인.

run.sh(속도 측정)와 predict_split.py(정확도 측정)가 이 파일 하나를 같이 쓴다.
두 측정이 같은 전처리·후처리를 거쳐야 "같은 시스템"이라고 말할 수 있고,
달라지는 것은 점수 임계값(conf) 하나뿐이다.

계산은 예선과 똑같이 맞췄다.
  - letterbox    : 예선 scripts/onnx_common.py (= Ultralytics LetterBox auto=False)
                   scaleup=False 를 주면 Ultralytics LetterBox(scaleup=False) 처럼 키우지는 않는다
                   (줄이기만 한다). 본선 NPU 경로가 쓴다 (backends.HAILO_SCALEUP).
  - NMS          : Ultralytics 8.4.108 non_max_suppression (클래스별, best class, max_wh 오프셋)
  - 좌표 복원    : Ultralytics 8.4.108 scale_boxes + clip_boxes
  - KITTI 한 줄  : 예선 scripts/predict_kitti.py 와 같은 형식
torch 없이 numpy·OpenCV 만 쓴다 (Pi 에 torch 를 깔지 않기 위해).
"""
from __future__ import annotations

import hashlib
from pathlib import Path

import cv2
import numpy as np

CLASSES = ("Car", "Pedestrian", "Cyclist")
IMG_W, IMG_H = 1248, 384          # 선언한 입력 크기 (가로 x 세로)
PAD_VALUE = 114                   # Ultralytics letterbox 여백 값
MAX_WH = 7680                     # Ultralytics 클래스별 NMS 오프셋
MAX_NMS = 30000                   # Ultralytics NMS 입력 후보 상한
DFL_BINS = 16                     # YOLO11 검출 헤드가 상자 한 변을 나타내는 분포 칸 수 (reg_max)

# 예선 predict_kitti.py 와 같은 자리 채움 값 (2D 평가에 쓰이지 않는 칸)
_KITTI_HEAD = "-1 -1 -10"
_KITTI_3D = "-1 -1 -1 -1000 -1000 -1000 -10"


# ── 전처리 ──────────────────────────────────────────────────────────
def letterbox(image_bgr: np.ndarray, width: int = IMG_W, height: int = IMG_H,
              scaleup: bool = True) -> np.ndarray:
    """비율을 유지해 줄이고 남는 곳을 114 로 채운다. 예선 onnx_common.letterbox 와 같다.

    scaleup=False 면 배율을 1 이하로 묶는다: 입력 크기보다 작은 이미지는 키우지 않고 가운데에 둔다.
    """
    h0, w0 = image_bgr.shape[:2]
    ratio = min(height / h0, width / w0)
    if not scaleup:
        ratio = min(ratio, 1.0)
    new_w, new_h = int(round(w0 * ratio)), int(round(h0 * ratio))
    dw, dh = (width - new_w) / 2, (height - new_h) / 2
    if (w0, h0) != (new_w, new_h):
        image_bgr = cv2.resize(image_bgr, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
    top, bottom = int(round(dh - 0.1)), int(round(dh + 0.1))
    left, right = int(round(dw - 0.1)), int(round(dw + 0.1))
    out = cv2.copyMakeBorder(image_bgr, top, bottom, left, right,
                             cv2.BORDER_CONSTANT, value=(PAD_VALUE,) * 3)
    if out.shape[:2] != (height, width):
        raise AssertionError(f"letterbox 결과 {out.shape[:2]}, 기대값 {(height, width)}")
    return out


def to_float_nchw(image_bgr: np.ndarray) -> np.ndarray:
    """ONNX Runtime 용: letterbox -> RGB -> CHW -> float32/255, (1,3,H,W). 예선 preprocess 와 같다."""
    image = letterbox(image_bgr)
    tensor = image[:, :, ::-1].transpose(2, 0, 1)
    tensor = np.ascontiguousarray(tensor, dtype=np.float32) / 255.0
    return tensor[None]


def letterbox_rgb(image_bgr: np.ndarray, out: np.ndarray | None = None,
                  width: int = IMG_W, height: int = IMG_H, scaleup: bool = True) -> np.ndarray:
    """letterbox + BGR->RGB 를 한 번에: 여백(114)을 채운 버퍼의 가운데에 OpenCV 색 변환으로 바로 쓴다.

    결과는 np.ascontiguousarray(letterbox(image_bgr, scaleup=scaleup)[:, :, ::-1]) 와 바이트 단위로
    같다 (같은 cv2.resize, 같은 여백 계산; 색 변환은 채널 순서만 바꾼다). numpy 역순 복사보다
    Pi 에서 전처리가 6.06 -> 1.7 ms 로 줄었다 (11/27 pre_probe). out 을 주면 그 버퍼에 쓴다
    (HailoRT 입력 버퍼에 바로 쓰기 위해, (height, width, 3) uint8 C 연속이어야 한다).
    scaleup=False 면 KITTI 프레임(1242x375 등)은 크기 조절 없이 색 변환만 해서 가운데에 놓인다
    (Pi 전처리 2.20 -> 0.35 ms, 11/27 lat_probe).
    """
    h0, w0 = image_bgr.shape[:2]
    ratio = min(height / h0, width / w0)
    if not scaleup:
        ratio = min(ratio, 1.0)
    new_w, new_h = int(round(w0 * ratio)), int(round(h0 * ratio))
    dw, dh = (width - new_w) / 2, (height - new_h) / 2
    top, bottom = int(round(dh - 0.1)), int(round(dh + 0.1))
    left, right = int(round(dw - 0.1)), int(round(dw + 0.1))
    if top + new_h + bottom != height or left + new_w + right != width:
        raise AssertionError(f"letterbox 결과 {(top + new_h + bottom, left + new_w + right)}, 기대값 {(height, width)}")
    if out is None:
        out = np.empty((height, width, 3), dtype=np.uint8)
    elif out.shape != (height, width, 3) or out.dtype != np.uint8 or not out.flags.c_contiguous:
        raise ValueError(f"out 버퍼 {out.shape} {out.dtype}, 기대값 ({height}, {width}, 3) uint8 C 연속")
    out[:top] = PAD_VALUE
    out[top + new_h:] = PAD_VALUE
    out[top:top + new_h, :left] = PAD_VALUE
    out[top:top + new_h, left + new_w:] = PAD_VALUE
    if (w0, h0) != (new_w, new_h):
        image_bgr = cv2.resize(image_bgr, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
    roi = out[top:top + new_h, left:left + new_w]
    res = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB, dst=roi)
    if res is not None and not np.shares_memory(res, out):   # 바인딩이 사본을 돌려준 경우
        roi[...] = res
    return out


def letterbox_rgb_nhcw(image_bgr: np.ndarray, out: np.ndarray | None = None,
                       width: int = IMG_W, height: int = IMG_H, scaleup: bool = True) -> np.ndarray:
    """letterbox + BGR->RGB 를 Hailo 장치 입력 순서 NHCW (height, 3, width) 로 바로 쓴다.

    결과는 letterbox_rgb(...).transpose(0, 2, 1) 와 바이트 단위로 같다 (같은 cv2.resize, 같은 여백 계산;
    cv2.split 이 B·G·R 평면을 각 행의 R·G·B 칸에 나눠 쓸 뿐이다). HEF 의 입력 스트림은 NHCW 인데
    NHWC 를 넘기면 HailoRT 가 매 프레임 CPU 에서 1.44 MB 를 재배열한다. Pi 에서 그 재배열이
    추론 시간 14.7 ms 중 약 5 ms 였다 (11/28 fmt_probe: NHCW 로 넘기면 9.6 ms, 검출은 30장 모두 같음).
    여기 드는 비용은 NHWC 로 쓸 때와 거의 같다 (Pi 1.75 vs 1.62 ms, 11/28 nhcw_pre_probe).
    평면별로 따로 크기를 조절하면 더 빠르지만 1채널 resize 의 반올림이 달라 바이트가 달라지므로 쓰지 않는다.
    """
    h0, w0 = image_bgr.shape[:2]
    ratio = min(height / h0, width / w0)
    if not scaleup:
        ratio = min(ratio, 1.0)
    new_w, new_h = int(round(w0 * ratio)), int(round(h0 * ratio))
    dw, dh = (width - new_w) / 2, (height - new_h) / 2
    top, bottom = int(round(dh - 0.1)), int(round(dh + 0.1))
    left, right = int(round(dw - 0.1)), int(round(dw + 0.1))
    if top + new_h + bottom != height or left + new_w + right != width:
        raise AssertionError(f"letterbox 결과 {(top + new_h + bottom, left + new_w + right)}, 기대값 {(height, width)}")
    if out is None:
        out = np.empty((height, 3, width), dtype=np.uint8)
    elif out.shape != (height, 3, width) or out.dtype != np.uint8 or not out.flags.c_contiguous:
        raise ValueError(f"out 버퍼 {out.shape} {out.dtype}, 기대값 ({height}, 3, {width}) uint8 C 연속")
    out[:top] = PAD_VALUE
    out[top + new_h:] = PAD_VALUE
    out[top:top + new_h, :, :left] = PAD_VALUE
    out[top:top + new_h, :, left + new_w:] = PAD_VALUE
    if (w0, h0) != (new_w, new_h):
        image_bgr = cv2.resize(image_bgr, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
    planes = [out[top:top + new_h, c, left:left + new_w] for c in (2, 1, 0)]   # split 순서 B, G, R
    res = cv2.split(image_bgr, planes)
    for dst, src in zip(planes, res):
        if not np.shares_memory(src, out):          # 바인딩이 사본을 돌려준 경우
            dst[...] = src
    return out


def to_uint8_nhwc(image_bgr: np.ndarray, scaleup: bool = True) -> np.ndarray:
    """Hailo 용: letterbox -> RGB, uint8 (1,H,W,3). 정규화(/255)는 HEF 안에서 한다고 가정."""
    return letterbox_rgb(image_bgr, scaleup=scaleup)[None]


def to_uint8_nhwc_reference(image_bgr: np.ndarray) -> np.ndarray:
    """11/27 까지 쓰던 구현 (letterbox 뒤 numpy 역순 복사). letterbox_rgb 가 같은지 확인하는 기준."""
    image = letterbox(image_bgr)
    return np.ascontiguousarray(image[:, :, ::-1])[None]


# ── 후처리 ──────────────────────────────────────────────────────────
def nms(boxes: np.ndarray, scores: np.ndarray, iou_thres: float, max_keep: int = 0) -> np.ndarray:
    """점수 높은 순 greedy NMS. torchvision.ops.nms 와 같은 규칙(IoU > 임계값이면 제거).

    max_keep 개를 남기면 멈춘다. greedy 는 점수 순이라 앞의 max_keep 개는 끝까지 돈 결과와
    같으므로(Ultralytics 는 전부 돈 뒤 [:max_det] 로 자른다) 결과는 그대로이고 시간만 줄어든다.
    """
    order = np.argsort(-scores, kind="stable")
    x1, y1, x2, y2 = boxes[:, 0], boxes[:, 1], boxes[:, 2], boxes[:, 3]
    areas = (x2 - x1) * (y2 - y1)
    keep = []
    with np.errstate(divide="ignore", invalid="ignore"):
        while order.size:
            i = order[0]
            keep.append(i)
            if max_keep and len(keep) >= max_keep:
                break
            rest = order[1:]
            if not rest.size:
                break
            w = np.clip(np.minimum(x2[i], x2[rest]) - np.maximum(x1[i], x1[rest]), 0, None)
            h = np.clip(np.minimum(y2[i], y2[rest]) - np.maximum(y1[i], y1[rest]), 0, None)
            inter = w * h
            iou = inter / (areas[i] + areas[rest] - inter)
            order = rest[~(iou > iou_thres)]   # NaN 은 torchvision 처럼 남긴다
    return np.asarray(keep, dtype=np.int64)


def scale_boxes(boxes: np.ndarray, img0_shape: tuple[int, int],
                width: int = IMG_W, height: int = IMG_H, scaleup: bool = True) -> np.ndarray:
    """letterbox 좌표를 원본 이미지 좌표로. Ultralytics scale_boxes + clip_boxes 와 같다.

    scaleup 은 전처리 letterbox 에 준 값과 같아야 한다 (배율·여백을 같은 식으로 다시 계산한다).
    """
    h0, w0 = img0_shape[:2]
    gain = min(height / h0, width / w0)
    if not scaleup:
        gain = min(gain, 1.0)
    pad_x = round((width - round(w0 * gain)) / 2 - 0.1)
    pad_y = round((height - round(h0 * gain)) / 2 - 0.1)
    boxes = boxes.copy()
    boxes[:, [0, 2]] -= pad_x
    boxes[:, [1, 3]] -= pad_y
    boxes[:, :4] /= gain
    boxes[:, [0, 2]] = boxes[:, [0, 2]].clip(0, w0)
    boxes[:, [1, 3]] = boxes[:, [1, 3]].clip(0, h0)
    return boxes


def decode_yolo(output0: np.ndarray, img0_shape: tuple[int, int], conf: float,
                iou: float = 0.7, max_det: int = 300, scaleup: bool = True) -> np.ndarray:
    """디코딩까지 끝난 YOLO 출력 (1, 4+nc, N) -> 원본 좌표 검출 (k, 6) = x1,y1,x2,y2,score,cls.

    ONNX 모델(예선 FP32·INT8)은 디코딩을 그래프 안에서 하므로 이 함수로 충분하다.
    Hailo HEF 에서 NMS 까지 HailoRT 가 해 주는 경우에는 이 함수를 쓰지 않는다.
    """
    pred = output0[0]
    nc = pred.shape[0] - 4
    cls_scores = pred[4:4 + nc]
    best = cls_scores.max(axis=0)
    mask = best > conf                                  # Ultralytics: score > conf_thres
    if not mask.any():
        return np.zeros((0, 6), dtype=np.float32)
    xywh = pred[:4, mask].T
    score = best[mask]
    cls = cls_scores[:, mask].argmax(axis=0).astype(np.float32)
    xyxy = np.empty_like(xywh)
    xyxy[:, 0] = xywh[:, 0] - xywh[:, 2] / 2
    xyxy[:, 1] = xywh[:, 1] - xywh[:, 3] / 2
    xyxy[:, 2] = xywh[:, 0] + xywh[:, 2] / 2
    xyxy[:, 3] = xywh[:, 1] + xywh[:, 3] / 2
    if score.size > MAX_NMS:
        top = np.argsort(-score, kind="stable")[:MAX_NMS]
        xyxy, score, cls = xyxy[top], score[top], cls[top]
    keep = nms(xyxy + cls[:, None] * MAX_WH, score, iou, max_det)[:max_det]
    det = np.concatenate([xyxy[keep], score[keep, None], cls[keep, None]], axis=1)
    det[:, :4] = scale_boxes(det[:, :4], img0_shape, scaleup=scaleup)
    return det.astype(np.float32)


def decode_yolo_heads(heads, img0_shape: tuple[int, int], conf: float, iou: float = 0.7,
                      max_det: int = 300, cls_is_prob: bool = False, scaleup: bool = True) -> np.ndarray:
    """디코딩 전 검출 헤드 출력 -> 원본 좌표 검출 (k, 6). NMS 없이 컴파일한 Hailo HEF 용.

    heads       : [(box, cls), ...] 스트라이드 작은 순(8, 16, 32). NHWC float32
                  box (H, W, 64) = 상자 네 변(l, t, r, b) x DFL 16칸 logit, cls (H, W, nc)
    cls_is_prob : HEF 안에서 클래스 sigmoid 를 이미 했으면 True (아니면 여기서 한다)

    ONNX 그래프 끝부분(DFL softmax·기댓값 -> dist2bbox -> 스트라이드 곱, 클래스 sigmoid)을 같은
    순서로 계산한다. 점수가 conf 를 넘는 앵커만 상자를 계산해 원래 앵커 순서 그대로 (1, 4+nc, k) 로
    묶어 decode_yolo 에 넘긴다. decode_yolo 의 정렬은 stable 이라 전체 앵커를 넣은 것과 결과가 같다.
    """
    scores, boxes, anchors, strides = [], [], [], []
    for box, cls in heads:
        h, w = box.shape[:2]
        stride = IMG_H / h
        if cls.shape[:2] != (h, w) or box.shape[2] != 4 * DFL_BINS or IMG_W / w != stride:
            raise ValueError(f"헤드 모양이 맞지 않음: box {box.shape}, cls {cls.shape}, 입력 {IMG_W}x{IMG_H}")
        scores.append(cls.reshape(h * w, -1))
        boxes.append(box.reshape(h * w, 4 * DFL_BINS))
        gy, gx = np.meshgrid(np.arange(h, dtype=np.float32) + 0.5,
                             np.arange(w, dtype=np.float32) + 0.5, indexing="ij")
        anchors.append(np.stack([gx.ravel(), gy.ravel()], axis=1))   # Ultralytics make_anchors 순서
        strides.append(np.full(h * w, stride, dtype=np.float32))
    cls_all = np.concatenate(scores).astype(np.float32, copy=False)
    if not cls_is_prob:
        with np.errstate(over="ignore"):
            cls_all = (1.0 / (1.0 + np.exp(-cls_all))).astype(np.float32)
    mask = cls_all.max(axis=1) > conf
    if not mask.any():
        return np.zeros((0, 6), dtype=np.float32)
    logits = np.concatenate(boxes)[mask].reshape(-1, 4, DFL_BINS).astype(np.float32, copy=False)
    prob = np.exp(logits - logits.max(axis=2, keepdims=True))
    prob /= prob.sum(axis=2, keepdims=True)
    dist = prob @ np.arange(DFL_BINS, dtype=np.float32)          # (k, 4) 격자 단위 l, t, r, b
    anchor = np.concatenate(anchors)[mask]
    x1y1 = anchor - dist[:, :2]
    x2y2 = anchor + dist[:, 2:]
    xywh = np.concatenate([(x1y1 + x2y2) / 2, x2y2 - x1y1], axis=1) * np.concatenate(strides)[mask][:, None]
    compact = np.concatenate([xywh, cls_all[mask]], axis=1).T[None]
    return decode_yolo(np.ascontiguousarray(compact, dtype=np.float32), img0_shape, conf, iou, max_det,
                       scaleup=scaleup)


def kitti_lines(det: np.ndarray) -> str:
    """검출 (k,6) -> KITTI 라벨 형식 텍스트. 예선 predict_kitti.py 와 같은 자릿수."""
    rows = []
    for x1, y1, x2, y2, score, cls in det:
        rows.append(f"{CLASSES[int(cls)]} {_KITTI_HEAD} {x1:.2f} {y1:.2f} {x2:.2f} {y2:.2f} "
                    f"{_KITTI_3D} {score:.6f}\n")
    return "".join(rows)


# ── 입력과 기록 ─────────────────────────────────────────────────────
def load_frames(frame_dir: Path, ids: list[str]) -> list[np.ndarray]:
    """카메라 버퍼를 흉내 낸다: 원본 프레임(BGR, 디코드 완료)을 메모리에 올린다.

    공지 2판 기준 카메라 시나리오에서 미리 올려도 되는 것은 '카메라가 내놓는 형태의
    원본 프레임'까지다. letterbox·정규화·추론·후처리는 매 프레임 측정 안에서 한다.
    """
    frames = []
    for sample_id in ids:
        image = cv2.imread(str(frame_dir / f"{sample_id}.png"), cv2.IMREAD_COLOR)
        if image is None:
            raise FileNotFoundError(frame_dir / f"{sample_id}.png")
        frames.append(image)
    return frames


def read_ids(path: Path) -> list[str]:
    return [line.strip() for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]


def ids_sha256(ids: list[str]) -> str:
    """예선 make_splits.py 와 같은 규칙 (정렬한 id 를 한 줄씩)."""
    return hashlib.sha256("".join(f"{v}\n" for v in sorted(ids)).encode()).hexdigest()


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as source:
        for chunk in iter(lambda: source.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()
