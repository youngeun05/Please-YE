# results/finals_1206 — 본선 측정 기록과 실험 자료

[본선진행현황1206.md](../../본선진행현황1206.md)의 근거 자료다.

| 경로 | 내용 |
|---|---|
| `harness_logs/<측정 이름>/` | 하네스(t2bench) 출력 가운데 작은 파일만 옮긴 것: `result.json`(요약 수치), `env.json`(측정 환경·run.sh 해시), `samples.csv`(1초 간격 온도·클럭·메모리), `child_stderr.log`, `console.log`(하네스 화면 출력). 프레임별 원자료 `iters_raw.json`과 `child_stdout.log`는 커서(측정 하나에 약 24 MB) 넣지 않았다. 원본 폴더 전체는 작업 PC `Claude outputs\pi_logs\`에 이름 그대로 있고 최종 제출 zip에 넣는다 |
| `sustained_30min.png`, `make_sustained.py` | 12/6 공식 측정 30분의 1분별 지연·온도·클럭·메모리 그림과 그 스크립트 |
| `experiments_1206/` | 12/6 추가 실험 스크립트(`pi/`)와 분석 스크립트(`analyze.py`). 결과는 `experiments_1206/results/`: `summary.md`(자동 생성 표), 그림 4개, `progress.log`(Pi 실행 기록), `logs/<측정 이름>/`(위와 같은 작은 하네스 파일), `logs/<측정 이름>.console.log`, 사진별 지연 `logs/diverse_latency_eval_val.csv`, NPU 단독 측정 `logs/hailortcli2_*`(`hailortcli_*`는 Hailo-10H가 거부한 예전 명령의 오류 기록), Pi 전원 관리 칩 기록 `logs/power_*.pmic.txt`, NPU 휴지 확인 `logs/idle_probe/`(`idle_probe.console.log`는 같은 내용의 화면 출력). 이 폴더에서 `python analyze.py results`로 요약과 그림을 다시 만들 수 있다 |
| `experiments_1207/` | 12/7 추가 실험(12–20번): NPU 결과 반복성, 사진 조건 6가지에서의 정확도(FP32와 비교)·속도, CPU를 다른 프로그램과 나눠 쓸 때(우선순위, `taskset` 전용 코어), 속도 개선 시험. 스크립트 `pi/`, 분석 `analyze_1207.py`, 채점 결과 `scores/`, 결과 `results/`(`summary.md`, 그림 3개, 작은 하네스 파일). 설명은 [`README`](experiments_1207/README.md) |
| `final_run_tools/` | 공식 조건 측정 보조 스크립트(재부팅을 기다렸다가 2분 뒤 하네스를 띄움, 캐시 비우기 모의) |
| `repro_1208/` | 12/8 재현 확인: 제출 zip만으로 정확도 다시 채점, 사진 조건 예측 14세트 다시 채점, 분석 표 다시 만들기, 예선 FP32 ONNX에서 HEF를 처음부터 다시 만들어 Pi에서 정확도 비교. 설명은 [`README`](repro_1208/README.md) |

## 하네스 측정 목록

`label`이 `cold`인 것이 공식 조건(재부팅 2분 뒤 콜드 캐시) 측정이다. 공식 기록은 `final_cold_30min`(최종), `hailo_l1_cold_30min`(선언서 현재값), `cpu_0.9.2_cold_30min`(비교 기준) 세 개다.

| 측정 이름 | 시각 (Pi) | label | 길이 | 처리율 (장/초) | p50 / p99 (ms) | 최대 메모리 (MB) | 콜드 스타트 (s) | 무엇을 쟀나 |
|---|---|---|---:|---:|---:|---:|---:|---|
| `final_cold_30min` | 12/06 13:27 | cold | 30분 | **85.36** | **11.690 / 12.077** | 116.4 | 1.354 | **최종 시스템 공식 측정 (선언 목표 7개 달성)** |
| `final_warm_10min` | 12/06 14:00 | warm | 10분 | 85.35 | 11.685 / 12.077 | 116.5 | 0.753 | 최종 시스템 웜 참고 측정 (선언서 6절 "희망") |
| `runsh_switch_1min` | 11/28 15:18 | test | 1분 | 84.49 | 11.697 / 12.078 | 116.5 | 0.752 | run.sh를 NPU 버전으로 바꾼 뒤 확인 |
| `final_v2_pipe_5min` | 11/28 06:30 | test | 5분 | 107.20 | 12.766 / 13.011 | 118.0 | 0.753 | 최종 구성 + 2단 파이프라인 (쓰지 않음) |
| `final_v2_30min_warm` | 11/28 05:59 | test | 30분 | 85.07 | 11.729 / 12.130 | 116.6 | 0.752 | 최종 구성 30분 웜 |
| `test_optmax_10min` | 11/28 05:44 | test | 10분 | 84.82 | 11.758 / 12.157 | 116.5 | 0.753 | 컴파일러 최적화 max HEF 첫 시험 |
| `final_nhcw_30min_warm` | 11/28 04:11 | test | 30분 | 81.72 | 12.207 / 12.644 | 114.1 | 0.702 | NHCW 입력 (예전 HEF) 30분 |
| `final_nhcw_pipe_5min` | 11/28 03:50 | test | 5분 | 101.87 | 13.248 / 13.441 | 115.8 | 0.753 | NHCW + 2단 파이프라인 (예전 HEF) |
| `final_nhcw_10min` | 11/28 03:37 | test | 10분 | 81.81 | 12.185 / 12.617 | 114.2 | 0.702 | NHCW 입력 (예전 HEF) |
| `final_noup_10min` | 11/28 02:37 | test | 10분 | 64.35 | 15.477 / 15.878 | 112.5 | 0.752 | 키우지 않는 letterbox (보행자 정확도 미달로 버림) |
| `hailo_l1_cold_30min` | 11/27 15:21 | cold | 30분 | 47.15 | 21.115 / 21.674 | 219.1 | 3.608 | **선언서 현재값** (NPU, 11/26 HEF) |
| `hailo_l1_10min` | 11/26 21:17 | — | 10분 | 47.14 | 21.110 / 21.653 | 220.5 | 1.605 | 직접 변환한 HEF 첫 측정 |
| `cpu_0.9.2_cold_30min` | 11/24 14:53 | cold | 30분 | 11.77 | 84.596 / 90.692 | 271.4 | 3.863 | **비교 기준** (Pi CPU, INT8 ONNX) |
| `cpu_0.9.1_30min` | 11/23 15:46 | — | 30분 | 11.74 | 84.922 / 88.357 | 272.8 | 1.656 | CPU, 하네스 0.9.1 |
| `cpu_0.9.1_10min` | 11/23 15:25 | — | 10분 | 11.72 | 84.795 / 92.191 | 272.8 | 1.660 | CPU, 하네스 0.9.1 |

`run_hailo.sh`·`run_hailo_pipe.sh`·`run_hailo_optmax.sh`로 잰 시험 측정은 `env.json`의 `run_target`에 그 이름이 남는다. 공식 측정은 모두 `--run ./run.sh`다.
