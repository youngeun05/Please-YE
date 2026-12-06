# bench — 영은아부탁해 본선 측정 코드 (최종: Hailo-10H NPU)

| 파일 | 역할 |
|---|---|
| `run.sh` | 하네스가 실행하는 파일. 공식 템플릿 구조 그대로, `exec` 로 프로세스 하나. 2026-11-28부터 NPU(HEF) 버전이고, `run_hailo.sh` 와 바이트 단위로 같다 |
| `run_cpu.sh` | 11/24 CPU 공식 측정 때의 run.sh (ONNX Runtime INT8, sha256 e3cf02ef…). 그 측정 로그의 해시가 이 파일이다 |
| `run_hailo.sh` | NPU 버전. 11/26~11/28 측정 로그가 이 이름으로 남아 있어서 함께 둔다 |
| `run_hailo_pipe.sh` | 전처리와 추론을 겹치는 2단 파이프라인 시험판 (최종 시스템에는 쓰지 않음) |
| `kitti_pipeline.py` | 공용 전처리·후처리 (예선 letterbox, Ultralytics 8.4.108 NMS·좌표 복원과 같은 계산) |
| `backends.py` | 추론 백엔드. CPU(ONNX Runtime)와 Hailo-10H(HailoRT 5.1). Hailo 는 NMS 를 넣은 HEF·안 넣은 HEF 둘 다 받음 |
| `predict_split.py` | 정확도용. 같은 파이프라인으로 eval_val 등을 추론해 KITTI txt 저장 (conf 0.001) |
| `compare_backends.py` | HEF 검산용. 같은 프레임에서 CPU 와 Hailo 검출을 맞대 일치율을 보여 줌 (속도 측정 아님) |
| `prepare_frames.py` | 카메라 버퍼용 원본 프레임 30장을 `frames/` 로 복사하고 해시 기록 |
| `frames.txt` | 버퍼 프레임 목록. internal_val 에서 고르게 30장 (eval_val 은 정확도 검증용으로 남김) |

run.sh 와 predict_split.py 는 같은 코드를 쓰고 점수 임계값만 다릅니다 (속도 0.25, 채점 0.001).
선언서에 두 값을 모두 적으세요.

## 0. PC00 에서 먼저: 예선 숫자가 그대로 나오는지 검산 (필수)

이 코드가 예선과 같은 계산을 하는지 확인하는 단계입니다. 여기서 숫자가 안 맞으면 Pi 로 가지 마세요.

```powershell
cd bench
python predict_split.py --backend cpu --model <prelim-v1 의 yolo11n_kitti_1248x384_int8.onnx> `
  --images D:\datasets\KITTI\training\image_2 --split ..\splits\internal_val.txt --out preds\internal_val_int8
python ..\scripts\evaluate_kitti.py --kitti-root D:\datasets\KITTI --split ..\splits\internal_val.txt `
  --predictions preds\internal_val_int8 --output internal_val_int8.json
```

예선 기록의 같은 모델 internal_val 값과 0.05점 안이면 정상입니다 (FP32 ONNX 로 하면 95.5811 과 비교).

## 1. 폴더 준비 (PC00 에서, 한 번)

```powershell
python prepare_frames.py --images D:\datasets\KITTI\training\image_2   # frames/ 30장 + frames.sha256
mkdir models   # prelim-v1 의 INT8 ONNX 를 복사, SHA-256 이 MODELS.md 와 같은지 확인
scp -r bench pleaseye@pleaseye-pi.local:~    # 대상은 ~ (홈). ~/bench 로 쓰면 ~/bench 가 이미 있을 때 ~/bench/bench 가 생김
```

## 2. Pi 준비 (한 번)

```bash
sudo apt install -y python3-venv python3-opencv
cd ~/bench && python3 -m venv --system-site-packages .venv   # HailoRT 파이썬 패키지도 보이게
.venv/bin/pip install onnxruntime==1.24.4                     # 예선과 같은 버전 (aarch64 휠이 없으면 최신)
```

최종 시스템은 이 venv 에 헤드리스 OpenCV 도 필요합니다 (시스템 OpenCV 전체판을 쓰면 피크 메모리 약 219 MB, 콜드 스타트 약 3.6초):

```bash
.venv/bin/pip install opencv-python-headless==4.10.0.84
```

run.sh 는 `bench/.venv` 가 있으면 그 파이썬을 씁니다. venv 가 없으면 시스템 python3 로 돌아가 위 숫자가 됩니다.

## 3. 하네스 (0.9.1)

```bash
cd ~/bench
grep HARNESS_VERSION ~/t2bench.py     # "0.9.1" 이어야 함 (sha256 096770002c19…)
python3 ~/t2bench.py --run ./run.sh --minutes 10 --out ~/logs/cpu_0.9.1_10min --team 영은아부탁해
```

공지(질의응답 2판 6절)대로 10분 점검을 먼저 하고 30분 본 측정. sudo 없이 일반 사용자로 실행합니다.

확인 (`result.json`): `harness_version` 0.9.1, `malformed_lines` 0, `peak_rss_mb` 값 있음·`proc_count_max` 1, `needed_sigkill` false, ITER 의 `det` 가 0 이 아닌지.
`child_stderr.log` 첫 줄은 onnxruntime 의 GPU 탐지 경고(Pi 에 GPU 가 없어서 나옴, 무해), 둘째 줄이 설정 기록(모델 해시·프레임 목록 해시).
콘솔의 `[주의] PCIe Gen3 가 아닙니다` 는 0.9.1 결함(317행이 "8.0GT/s" 를 "8GT" 글자로 검사)이라 무시. 실제 속도는 `env.json` 의 `pcie_link_speed` (8.0GT/s = Gen3).
30분 본 측정 전: 부팅 후 몇 분 기다리기, `systemctl --user stop pipewire pipewire-pulse wireplumber`, SSH 로 다른 작업 금지.

## 4. 보드 정확도 (선언용, eval_val)

eval_val 이미지 1,000장(약 0.9GB)을 Pi 로 옮긴 뒤:

```bash
.venv/bin/python3 predict_split.py --backend cpu --model models/yolo11n_kitti_1248x384_int8.onnx \
  --images ~/kitti/training/image_2 --split ~/splits/eval_val.txt --out preds/eval_val_cpu_int8
```

결과 폴더를 PC00 으로 가져와 0번과 같은 평가기로 채점합니다. eval_val 은 선언·최종 시스템에만 씁니다.

## 5. HEF 가 나오면

`HailoBackend` 가 기대하는 HEF: 입력 UINT8 RGB 1248×384 (letterbox 한 그대로), 정규화(/255)는 HEF 안(.alls `normalization`).
출력은 둘 중 하나면 됩니다.

- NMS 를 넣은 HEF (`nms_postprocess`): HailoRT 가 디코딩·NMS. 점수·IoU 임계값과 클래스당 최대 박스 수는
  만들 때 정하므로 속도(0.25)·채점(0.001)용으로 백엔드를 따로 만듭니다. HailoRT NMS 는 앵커 하나가 여러 클래스로
  나올 수 있어 CPU(가장 높은 클래스 하나)와 정확도가 조금 다를 수 있습니다.
- NMS 없는 HEF (검출 헤드 마지막 conv 6개, 스케일마다 상자 64ch + 클래스 3ch): CPU 와 같은 디코딩·NMS 를 numpy 로
  합니다. 클래스 sigmoid 가 HEF 안에 있는지는 백엔드가 만들 때 스스로 확인합니다.
  PC00 에서 FP32 ONNX 의 헤드 출력으로 검산: 버퍼 프레임 30장, conf 0.25·0.001 모두 검출 개수·클래스·순서가
  같고 좌표·점수 차이 2e-4 미만 (11/25).

순서:

```bash
cd ~/bench
sha256sum models/<우리>.hef                                   # 기록
.venv/bin/python3 compare_backends.py --hef models/<우리>.hef --limit 10   # 일치율 80% 미만이면 원인부터
.venv/bin/python3 predict_split.py --backend hailo --model models/<우리>.hef \
  --images ~/kitti/training/image_2 --split ~/splits/eval_val.txt --out preds/eval_val_hailo   # PC00 에서 채점
```

속도는 run.sh 의 세 줄만 바꿔 하네스로 잽니다 (`exec`·ITER 출력·SIGTERM 처리는 그대로). 2026-11-28부터 run.sh 가 이 상태입니다:

```python
BACKEND   = "hailo"
MODEL     = BENCH / "models" / "<우리>.hef"
backend = make_backend(BACKEND, MODEL, THREADS, conf=CONF, iou=IOU, max_det=MAX_DET)
```

우리 HEF 전에 연결만 시험하려면 Pi 의 예제 HEF 를 씁니다 (COCO car·person 을 Car·Pedestrian 으로 바꿔 대조):
`.venv/bin/python3 compare_backends.py --hef /usr/share/hailo-models/yolov11m_h10.hef --npu-class-map 2:0,0:1 --limit 10`

## 주의

- run.sh 를 바꾸면 해시가 바뀝니다. 30분 측정 중에는 선언한 설정을 그대로 둡니다.
- 프레임 30장은 피크 메모리에 들어갑니다 (장당 약 1.4MB). 선언한 뒤에는 수를 바꾸지 않습니다.
- 이 코드는 대화 환경에서 가짜 모델로 하네스 0.9.1 까지 돌려 동작만 확인했습니다. 속도 숫자는 의미가 없고, 정확도는 0번 검산으로 확인해야 합니다.
