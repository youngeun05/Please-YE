"""추론 백엔드. run.sh 와 predict_split.py 가 같은 백엔드를 쓴다.

모든 백엔드는 세 가지만 제공한다.
    prepare(frame_bgr)                      -> 모델 입력 (전처리, 매 프레임 측정 안)
    infer(tensor)                           -> 모델 출력
    detect(output, img0_shape, conf, iou)   -> (k,6) 원본 좌표 검출 (후처리)
"""
from __future__ import annotations

import atexit
import gc
import time
from pathlib import Path

import numpy as np

import kitti_pipeline as kp

# NPU 경로의 letterbox 는 예선·CPU 와 같은 scaleup=True (KITTI 1242x375 를 0.48 % 키워 1248x377 + 여백).
# 키우지 않는 letterbox(scaleup=False)는 Pi 전처리를 2.20 -> 0.35 ms 로 줄이지만 (11/27 lat_probe),
# 양자화한 HEF 의 보행자 정확도를 떨어뜨려 쓰지 않는다 (11/28):
#   - Pi eval_val: 평균 94.32 -> 94.06, Pedestrian 91.94 -> 90.60 (선언 하한 90.8 미달),
#     짝지은 부트스트랩 Ped 차이 1.33 [-0.10, 2.55], P(>0) 0.966
#   - internal_val (PC 에뮬레이터): Ped 94.14 -> 93.27; 양자화 전 모델은 떨어지지 않는다 (93.68 -> 94.04)
#   - 키우지 않은 이미지로 다시 보정해도 (93.43), QFT 미세조정을 해도 (93.33) 회복되지 않았다
# 속도는 대신 입력을 HEF 의 장치 순서(NHCW)로 넘겨 얻는다 (아래 HailoBackend, kp.letterbox_rgb_nhcw).
# 속도(run.sh)와 정확도(predict_split.py)가 같은 HailoBackend 를 쓰므로 둘 다 같은 값을 탄다.
HAILO_SCALEUP = True
MIN_BOX_PX = 0.01      # 이보다 좁거나 낮은 상자는 버린다 (아래 _drop_degenerate)


def _drop_degenerate(det: np.ndarray) -> np.ndarray:
    """폭이나 높이가 MIN_BOX_PX 미만인 상자를 뺀다.

    scaleup=False 에서는 좌우 여백(3 px 등)이 생겨, 여백 안에만 걸친 상자가 원본 좌표로 잘리면
    폭이 0 이 된다 (scaleup=True 에서도 여백은 위아래에 있어 같은 일이 생길 수 있다). 이런 상자는 어떤 정답과도 겹칠 수 없고, KITTI 평가기는 x2<=x1 인 줄을
    받지 않는다 (11/27 에뮬레이터 실행에서 점수 0.0013 짜리 1개). 0.01 px 이상이면 소수 둘째 자리로
    쓴 좌표도 서로 다르다.
    """
    keep = (det[:, 2] - det[:, 0] >= MIN_BOX_PX) & (det[:, 3] - det[:, 1] >= MIN_BOX_PX)
    return det if keep.all() else det[keep]


class CpuOrtBackend:
    """예선 ONNX 모델(FP32 또는 INT8 QDQ)을 Pi CPU 에서 ONNX Runtime 으로 돌린다.

    NPU 이식 전 현재값을 재기 위한 보험이자, NPU 효과를 보여 줄 비교 기준이다.
    """

    name = "cpu-onnxruntime"

    def __init__(self, model_path: Path, threads: int = 4):
        import onnxruntime as ort

        options = ort.SessionOptions()
        options.intra_op_num_threads = threads
        options.inter_op_num_threads = 1
        options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        self.session = ort.InferenceSession(str(model_path), options,
                                            providers=["CPUExecutionProvider"])
        model_input = self.session.get_inputs()[0]
        if list(model_input.shape) != [1, 3, kp.IMG_H, kp.IMG_W]:
            raise SystemExit(f"{model_path}: 입력 {model_input.shape}, 기대값 [1,3,{kp.IMG_H},{kp.IMG_W}]")
        self.input_name = model_input.name
        self.output_name = self.session.get_outputs()[0].name
        self.version = f"onnxruntime {ort.__version__}, threads={threads}"

    def prepare(self, frame_bgr: np.ndarray) -> np.ndarray:
        return kp.to_float_nchw(frame_bgr)

    def infer(self, tensor: np.ndarray) -> np.ndarray:
        return self.session.run([self.output_name], {self.input_name: tensor})[0]

    def detect(self, output, img0_shape, conf: float, iou: float = 0.7, max_det: int = 300):
        return kp.decode_yolo(output, img0_shape, conf, iou, max_det)


class HailoBackend:
    """Hailo-10H 백엔드 (HailoRT 5.1 Python, InferModel 방식).

    입력: letterbox 한 RGB uint8. HEF 의 장치 입력 스트림이 NHCW 이면 (우리 HEF) 그 순서
    (H, 3, W) 로 직접 만들어 넘기고 (kp.letterbox_rgb_nhcw), 아니면 (H, W, 3) 을 넘긴다.
    두 경우 장치에 들어가는 바이트는 같고, NHCW 로 넘기면 HailoRT 가 CPU 에서 재배열하지 않는다.
    정규화(/255)는 HEF 안(.alls normalization)에 있다고 본다.
    HEF 출력은 두 가지를 모두 받는다.
      - NMS 를 넣은 HEF(.alls 의 nms_postprocess): HailoRT 가 디코딩·NMS 를 하고 클래스별 박스
        (0~1 정규화 y1, x1, y2, x2, score)를 준다. 점수·IoU 임계값과 클래스당 최대 박스 수는
        configure 전에 정해야 하므로 만들 때 conf 를 받는다 (속도 0.25, 채점 0.001 을 따로 만든다).
        HailoRT NMS 는 앵커 하나가 여러 클래스로 나올 수 있어 CPU(가장 높은 클래스 하나)와 조금 다르다.
      - NMS 없는 HEF: 검출 헤드의 마지막 conv 6개(스케일마다 상자 64ch, 클래스 3ch)를 받아
        kp.decode_yolo_heads 로 CPU 백엔드와 같은 디코딩·NMS 를 한다. 클래스 출력에 sigmoid 가
        HEF 안에 들어 있는지는 만들 때 회색 화면 한 장으로 확인한다 (logit 이면 음수가 나온다).
    처음 HEF 를 받으면 compare_backends.py 로 CPU 결과와 상자를 대조한다.
    """

    name = "hailo10h"

    def __init__(self, hef_path: Path, conf: float | None = None, iou: float = 0.7,
                 max_det: int = 300, timeout_ms: int = 10000, scaleup: bool | None = None):
        import hailo_platform
        from hailo_platform import FormatOrder, FormatType, HailoSchedulingAlgorithm, VDevice

        self.scaleup = HAILO_SCALEUP if scaleup is None else bool(scaleup)

        params = VDevice.create_params()
        params.scheduling_algorithm = HailoSchedulingAlgorithm.ROUND_ROBIN
        self._vdevice = VDevice(params)
        atexit.register(self.close)          # 프로세스가 끝날 때 모델 -> 장치 순서로 놓는다
        model = self._vdevice.create_infer_model(str(hef_path))
        model.set_batch_size(1)
        in_shape = tuple(model.input().shape)
        if len(in_shape) != 3 or in_shape[2] != 3:
            raise SystemExit(f"{hef_path}: 입력 {in_shape}, 기대값 (H, W, 3)")
        self.in_h, self.in_w = int(in_shape[0]), int(in_shape[1])
        model.input().set_format_type(FormatType.UINT8)
        # 장치 입력 스트림 순서. NHCW 면 그 순서로 직접 넘겨 HailoRT 의 CPU 재배열(Pi 약 5 ms)을 없앤다.
        stream_order = model.hef.get_input_stream_infos()[0].format.order
        self.nhcw = stream_order == FormatOrder.NHCW and (self.in_w, self.in_h) == (kp.IMG_W, kp.IMG_H)
        if self.nhcw:
            model.input().set_format_order(FormatOrder.NHCW)
        self.input_order = "NHCW" if self.nhcw else "NHWC"
        self._in_buf_shape = (self.in_h, 3, self.in_w) if self.nhcw else (self.in_h, self.in_w, 3)

        names = list(model.output_names)
        outputs = [model.output(n) for n in names]
        self.nms = any(o.is_nms for o in outputs)
        if self.nms:
            if len(outputs) != 1:
                raise SystemExit(f"{hef_path}: NMS 출력이 {len(outputs)}개, 1개만 지원")
            if conf is None:
                raise SystemExit("NMS 가 들어간 HEF 는 만들 때 conf 가 필요합니다: make_backend(..., conf=CONF)")
            outputs[0].set_format_type(FormatType.FLOAT32)
            outputs[0].set_nms_score_threshold(conf)
            outputs[0].set_nms_iou_threshold(iou)
            outputs[0].set_nms_max_proposals_per_class(max_det)
            self.nms_conf, self.nms_iou, self.nms_max = conf, iou, max_det
        else:
            if (self.in_w, self.in_h) != (kp.IMG_W, kp.IMG_H):
                raise SystemExit(f"{hef_path}: NMS 없는 HEF 는 입력 {kp.IMG_W}x{kp.IMG_H} 만 지원 "
                                 f"(이 HEF {self.in_w}x{self.in_h})")
            for out in outputs:
                out.set_format_type(FormatType.FLOAT32)

        self._configured = model.configure()
        shapes = {n: tuple(model.output(n).shape) for n in names}
        self._shapes = shapes
        self._slots = None
        self._names = names
        self._bindings = self._configured.create_bindings(
            output_buffers={n: np.empty(shapes[n], dtype=np.float32) for n in names})
        self._timeout_ms = timeout_ms
        if self.nms:
            mode = f"HailoRT NMS score>={conf} iou={iou} max/class={max_det}"
        else:
            self._heads = _pair_heads(shapes)
            probe = self.infer(np.full(self._in_buf_shape, kp.PAD_VALUE, dtype=np.uint8))
            self.cls_is_prob = min(float(probe[c].min()) for _, c in self._heads) >= 0.0
            mode = f"raw heads, cls {'sigmoid in HEF' if self.cls_is_prob else 'logit'}"
        self.version = (f"hailort {hailo_platform.__version__}, {Path(hef_path).name}, "
                        f"input {self.in_w}x{self.in_h} letterbox scaleup={self.scaleup} {self.input_order}, {mode}")

    def close(self) -> None:
        """HailoRT 자원을 모델 -> 장치 순서로 놓는다 (atexit 로 자동 호출, 두 번 불러도 됨).

        모델(ConfiguredInferModel) 객체가 장치(VDevice)보다 늦게 지워지면, 그 소멸자가 이미 없는
        장치에 shutdown 을 보내며 "Lost communication with the server ... VDevice is released while
        the CIM is in use" 를 찍는다. shutdown() 을 먼저 불러도 소멸자가 다시 부르므로 소용없다.
        그래서 장치를 놓기 전에 모델 객체 자체를 없앤다 (HailoRT 가 권하는 with 블록이 끝날 때와 같은 정리).
        Pi 에서 세 순서를 비교해 이 순서만 오류가 없음을 확인 (11/25).
        """
        configured = getattr(self, "_configured", None)
        self._configured = self._bindings = self._slots = None
        if configured is not None:
            configured.__exit__(None, None, None)   # 안의 C++ 객체를 놓는다 -> 장치가 살아 있을 때 소멸자가 돈다
            del configured
            gc.collect()
        vdevice, self._vdevice = getattr(self, "_vdevice", None), None
        if vdevice is not None:
            vdevice.release()

    def prepare(self, frame_bgr: np.ndarray) -> np.ndarray:
        if self.nhcw:
            return kp.letterbox_rgb_nhcw(frame_bgr, scaleup=self.scaleup)
        if (self.in_w, self.in_h) == (kp.IMG_W, kp.IMG_H):
            return kp.letterbox_rgb(frame_bgr, scaleup=self.scaleup)
        # 예제 HEF(640x640 등)로 연결만 시험할 때. 우리 HEF 는 위 줄을 탄다.
        return np.ascontiguousarray(kp.letterbox(frame_bgr, self.in_w, self.in_h, scaleup=self.scaleup)[:, :, ::-1])

    def infer(self, tensor: np.ndarray):
        if tensor.shape != self._in_buf_shape:    # NHWC 와 NHCW 는 바이트 수가 같아 섞이면 조용히 틀린다
            raise ValueError(f"입력 {tensor.shape}, 이 백엔드는 {self.input_order} {self._in_buf_shape} (prepare() 를 쓸 것)")
        self._bindings.input().set_buffer(tensor)
        self._configured.run([self._bindings], self._timeout_ms)
        if self.nms:
            return self._bindings.output().get_buffer()        # 클래스별 (n, 5) 배열 목록
        return {n: self._bindings.output(n).get_buffer() for n in self._names}

    # ── 2단 파이프라인용 (run_hailo_pipe.sh): 전처리는 CPU, 추론은 NPU 에서 겹쳐 돈다 ─────────
    # HailoRT 5.1 의 run() 도 안에서 run_async() 뒤 wait() 를 부른다. 여기서는 둘을 떼어,
    # NPU 가 프레임 n 을 도는 동안 CPU 가 프레임 n+1 을 전처리한다. 슬롯(입력·출력 버퍼와
    # bindings 묶음)은 처음에 만들어 번갈아 쓴다 — 같은 슬롯은 그 프레임의 후처리가 끝난 뒤에만
    # 다시 채운다.
    def make_slots(self, count: int = 2) -> list:
        if (self.in_w, self.in_h) != (kp.IMG_W, kp.IMG_H):
            raise SystemExit(f"파이프라인은 입력 {kp.IMG_W}x{kp.IMG_H} HEF 만 지원 (이 HEF {self.in_w}x{self.in_h})")
        slots = []
        for _ in range(count):
            slot = _Slot()
            slot.inp = np.empty(self._in_buf_shape, dtype=np.uint8)
            slot.bindings = self._configured.create_bindings(
                output_buffers={n: np.empty(self._shapes[n], dtype=np.float32) for n in self._names})
            slot.bindings.input().set_buffer(slot.inp)       # 같은 버퍼를 계속 쓴다 (전처리가 여기에 바로 쓴다)
            slots.append(slot)
        self._slots = slots
        return slots

    def prepare_into(self, frame_bgr: np.ndarray, slot: "_Slot") -> None:
        """prepare() 와 같은 전처리를 슬롯의 입력 버퍼에 바로 쓴다 (결과 바이트는 prepare() 와 같다)."""
        if self.nhcw:
            kp.letterbox_rgb_nhcw(frame_bgr, out=slot.inp, scaleup=self.scaleup)
        else:
            kp.letterbox_rgb(frame_bgr, out=slot.inp, scaleup=self.scaleup)

    def submit(self, slot: "_Slot") -> None:
        """슬롯의 입력으로 NPU 추론을 시작하고 바로 돌아온다. 끝난 시각은 콜백이 slot.t_done 에 적는다."""
        def _done(completion_info, slot=slot):
            slot.t_done = time.perf_counter()
            slot.error = completion_info.exception
        slot.t_done, slot.error = 0.0, None
        slot.t_submit = time.perf_counter()
        slot.job = self._configured.run_async([slot.bindings], _done)

    def wait(self, slot: "_Slot"):
        """submit() 한 추론이 끝나기를 기다려 출력을 돌려준다 (infer() 와 같은 형태)."""
        slot.job.wait(self._timeout_ms)       # 작업과 콜백이 모두 끝날 때까지 기다린다
        slot.job = None
        if not slot.t_done:
            slot.t_done = time.perf_counter()
        if slot.error is not None:
            raise slot.error
        if self.nms:
            return slot.bindings.output().get_buffer()
        return {n: slot.bindings.output(n).get_buffer() for n in self._names}

    def detect(self, output, img0_shape, conf: float, iou: float = 0.7, max_det: int = 300):
        if self.nms:
            if conf < self.nms_conf or iou != self.nms_iou or max_det > self.nms_max:
                raise ValueError(f"HailoRT NMS 는 conf>={self.nms_conf}, iou={self.nms_iou}, "
                                 f"max_det<={self.nms_max} 로 만들어졌습니다 (요청 {conf}, {iou}, {max_det})")
            return hailo_nms_to_det(output, img0_shape, conf, max_det, self.in_w, self.in_h, scaleup=self.scaleup)
        heads = [(output[box], output[cls]) for box, cls in self._heads]
        return _drop_degenerate(kp.decode_yolo_heads(heads, img0_shape, conf, iou, max_det,
                                                     cls_is_prob=self.cls_is_prob, scaleup=self.scaleup))


class _Slot:
    """파이프라인 한 칸: 입력 버퍼, bindings, 진행 중인 job, 시각 (perf_counter 초)."""
    __slots__ = ("inp", "bindings", "job", "t_submit", "t_done", "error")

    def __init__(self):
        self.inp = self.bindings = self.job = self.error = None
        self.t_submit = self.t_done = 0.0


def _pair_heads(shapes: dict) -> list[tuple[str, str]]:
    """NMS 없는 HEF 의 출력 6개를 (상자, 클래스) 쌍으로 묶어 스트라이드 작은 순으로 정렬한다."""
    by_grid: dict = {}
    for name, shape in shapes.items():
        if len(shape) != 3:
            raise SystemExit(f"출력 {name} 모양 {shape}: (H, W, C) 가 아님")
        h, w, c = shape
        kind = "box" if c == 4 * kp.DFL_BINS else "cls" if c == len(kp.CLASSES) else None
        slot = by_grid.setdefault((h, w), {})
        if kind is None or kind in slot:
            raise SystemExit(f"출력 {name} 모양 {shape}: 상자(64ch)·클래스({len(kp.CLASSES)}ch) 헤드가 아님")
        slot[kind] = name
    heads = []
    for (h, w), slot in sorted(by_grid.items(), key=lambda item: -item[0][0]):
        if set(slot) != {"box", "cls"}:
            raise SystemExit(f"격자 {h}x{w} 에 상자·클래스 출력이 짝지어지지 않음: {slot}")
        heads.append((slot["box"], slot["cls"]))
    if len(heads) != 3:
        raise SystemExit(f"검출 헤드 {len(heads)}개, 기대값 3개 (스트라이드 8·16·32)")
    return heads


def hailo_nms_to_det(per_class, img0_shape, conf: float, max_det: int,
                     in_w: int = kp.IMG_W, in_h: int = kp.IMG_H, scaleup: bool = True) -> np.ndarray:
    """HailoRT NMS 출력(클래스별 [y1, x1, y2, x2, score], 0~1 정규화) -> 원본 좌표 검출 (k, 6).

    scaleup 은 전처리 letterbox 와 같은 값이어야 한다 (HailoBackend 는 self.scaleup 을 넘긴다).
    """
    rows = []
    for cls_id, boxes in enumerate(per_class):
        boxes = np.asarray(boxes, dtype=np.float32).reshape(-1, 5)
        boxes = boxes[boxes[:, 4] > conf]                     # CPU 와 같은 규칙: score > conf
        if len(boxes):
            rows.append(np.column_stack([boxes[:, 1] * in_w, boxes[:, 0] * in_h,
                                         boxes[:, 3] * in_w, boxes[:, 2] * in_h,
                                         boxes[:, 4], np.full(len(boxes), cls_id, dtype=np.float32)]))
    if not rows:
        return np.zeros((0, 6), dtype=np.float32)
    det = np.concatenate(rows).astype(np.float32)
    det = det[np.argsort(-det[:, 4], kind="stable")[:max_det]]
    det[:, :4] = kp.scale_boxes(det[:, :4], img0_shape, in_w, in_h, scaleup=scaleup)
    return _drop_degenerate(det)


def make_backend(kind: str, model_path: Path, threads: int = 4, conf: float | None = None,
                 iou: float = 0.7, max_det: int = 300):
    """conf·iou·max_det 는 Hailo 에서만 쓴다 (NMS 를 넣은 HEF 는 만들 때 임계값을 정해야 함)."""
    if kind == "cpu":
        return CpuOrtBackend(model_path, threads)
    if kind == "hailo":
        return HailoBackend(model_path, conf, iou, max_det)
    raise SystemExit(f"알 수 없는 백엔드: {kind}")
