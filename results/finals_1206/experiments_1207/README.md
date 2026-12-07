# experiments_1207 — 12/7 추가 실험 (공식 측정 아님)

12/6 공식 측정이 끝난 제출 시스템을 그대로 두고 조건만 바꿔 잰 기록이다. 결과 표는 [results/summary.md](results/summary.md), 설명은 [본선진행현황1206.md](../../../본선진행현황1206.md) 3.4절에 있다.

| 경로 | 내용 |
|---|---|
| `pi/run_1207.sh` | Pi 실험 12~17번 (NPU 결과 반복성, 사진 조건별 정확도·속도, CPU 점유 + 우선순위, 30분 점유) |
| `pi/run_1207b.sh`, `pi/run_1207d.sh` | Pi 실험 18·20번 (속도 개선 시험: 코어 고정, OpenCV 스레드 수, GC) |
| `pi/run_1207c.sh`, `pi/run_1207e.sh` | Pi 실험 19번 (실행할 때 `taskset`으로 인지 프로세스에 코어 1개·2개를 따로 줌) |
| `pi/corrupt.py` | 사진 조건 7가지(원본, 어두움, 눈부심, 노이즈, 흔들림, 안개, JPEG). PC와 Pi에서 바이트 단위로 같은 사진을 만든다 |
| `pi/corrupt_predict.py` | 조건을 적용한 eval_val 예측 (제출 코드의 전처리·추론·후처리를 그대로 부름) |
| `pi/make_frames.py` | 속도 측정용 버퍼 프레임 30장에 조건 적용 |
| `pi/make_variant.py` | 제출 run.sh에 1~2줄만 더한 시험용 복사본을 만든다 |
| `analyze_1207.py` | 표와 그림을 만든다: `python analyze_1207.py . --ref ../experiments_1206/results/logs --official ../harness_logs/final_cold_30min` |
| `scores/` | 조건별 채점 결과 (`<조건>_fp32.json`은 PC의 FP32 ONNX, `<조건>_npu.json`은 Pi의 제출 NPU 시스템)와 예측 기록 `*_manifest.json` |
| `results/logs/<측정 이름>/` | 하네스 출력 중 작은 파일 (`result.json`, `env.json`, `samples.csv`, `child_stderr.log`)과 화면 출력 `.console.log`, 예측 실행 기록 `acc_*.log` |
| `results/progress_1207.log` | Pi 실행 기록 |

예측 파일 자체와 하네스 프레임별 원자료(`iters_raw.json`, `child_stdout.log`, `samples.json`)는 커서 넣지 않았고 작업 PC `Claude outputs\experiments_1207\`에 있다.
