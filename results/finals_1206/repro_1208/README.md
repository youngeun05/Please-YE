# repro_1208 — 최종 결과보고서 수치의 재현 확인 (12/8)

최종 결과보고서(`트랙2_본선_영은아부탁해_결과보고서.docx`) 3.5절과 7.2절의 근거다. 보고서에 적은 수치를 다른 사람이 같은 파일로 다시 만들 수 있는지, 이 보고서를 쓰면서 새로 돌려 확인했다.

## 결과 한눈에

| 확인한 것 | 결과 | 기록 |
|---|---|---|
| 제출 zip만으로 정확도 다시 채점 | zip을 새로 풀어 `SHA256SUMS` 2,181개 확인, `eval/`만으로 94.31534317638709 (기대 결과와 같음) | 아래 명령 1 |
| 사진 조건별 정확도 14개 값 (보고서 7.1절) | 보관한 예측 14세트를 `eval/` 채점기로 다시 채점, 14개 모두 저장소 `experiments_1207/scores/`와 소수점 끝자리까지 같음 | `rescore_conditions.txt` |
| 실험 요약 표 (보고서 4·5·6절, 부록 A) | 저장소의 하네스 기록으로 `analyze.py`, `analyze_1207.py`를 다시 실행, `summary.md` 두 개가 글자 단위로 같음 | 아래 명령 3 |
| HEF 변환 (보고서 3.5절) | 보정 사진 묶음과 파싱 결과는 바이트 단위로 같음. 양자화는 INT8 가중치 2,580,021개 가운데 1개가 한 단계 다름. 이 차이로 HEF 바이트가 조금 다르지만, Pi에서 eval_val을 다시 채점하면 정확도가 소수점 끝자리까지 같음 | `compare_build_l1.txt`, `compare_optmax.txt`, `pi_rebuilt_hef.txt` |

## HEF를 처음부터 다시 만들기

예선 FP32 ONNX(`models/yolo11n_kitti_1248x384_fp32.onnx`, SHA-256 `f7c13c84…`, Release prelim-v1)에서 최종 HEF까지를 저장소 `hailo/`의 스크립트로 새 폴더에서 다시 만들었다(PC, WSL Ubuntu 22.04, Hailo DFC 5.1.0, GPU RTX 3080).

| 단계 | 원래 (11/26·11/28) | 다시 만든 것 (12/8) |
|---|---|---|
| 보정 사진 묶음 `make_calib.py` (KITTI calibration 분할 1,024장) | `2163d213…` | 같음 (바이트 단위) |
| 파싱 결과 HAR: 네트워크 구조 `.hn`, 가중치 `.npz` | HAR `11fdccd3…` | 구조·가중치 같음. HAR 해시는 보관용 메타데이터(시각·경로)만 달라 다름 |
| 양자화 결과 HAR (최적화 수준 1) | `455879c5…` | `ec6f2e6c…`. INT8 가중치 2,580,021개 가운데 1개(conv61)가 한 단계 다르고, 보정 통계·스케일 일부가 조금 다름 |
| 기본 컴파일 HEF (선언 때 HEF와 같은 설정) | `235505b6…` | `41537599…` (5,718,384 바이트 가운데 57바이트 다름) |
| 최종 HEF (컴파일 최적화 수준 max) | `40abee46…` | `8ac111f9…` (8,035,224 바이트로 크기 같음, 72바이트 다름). 컨텍스트 4개 |

- **차이가 생긴 곳:** 양자화 단계다. 입력(보정 사진 묶음, 파싱 결과)과 설정은 바이트 단위로 같은데 보정 통계·스케일이 아주 조금 다르게 나왔고, 그 결과 가중치 하나가 반올림 경계를 넘었다. 같은 PC·같은 DFC·같은 스크립트로 돌렸고 단계별 시간도 거의 같았다(통계 수집 24.8초 / 25.5초, bias correction 10.7분 / 10.4분). 병렬 부동소수점 합의 순서가 실행마다 달라지는 흔한 비결정성으로 보이며, 어느 연산에서 생겼는지까지는 확인하지 않았다.
- **결과에 미치는 영향:** 다시 만든 HEF로 Pi에서 eval_val 1,000장을 예측하면 1,000개 가운데 8개 파일에서 상자 좌표 하나가 0.01픽셀 다르고, 채점 결과는 평균·클래스별 모두 제출값과 같다(`pi_rebuilt_hef.txt`).
- 다시 만든 HEF는 `D:\hailo_work\repro_1208\`(작업 PC)와 Pi `~/exp/repro_1208/`에만 있다. 제출한 HEF와 `~/bench`는 바꾸지 않았다.

## 명령

1. 제출 zip만으로 정확도 다시 채점 (zip을 푼 폴더에서):
   ```bash
   sha256sum -c SHA256SUMS --quiet && cd eval && python scripts/evaluate_kitti.py --kitti-root kitti --split eval_val.txt --predictions predictions --output result.json
   ```
2. 사진 조건 예측 다시 채점: `bash rescore_conditions.sh <zip의 eval 폴더> <예측 폴더 상위> ../experiments_1207/scores` (예측 1만 4천 개는 커서 작업 PC `Claude outputs\experiments_1207\`에 보관)
3. 실험 요약 표 다시 만들기 (저장소의 `results/finals_1206/`를 복사한 곳에서, 원본 위에 덮어쓰지 않게):
   ```bash
   cd experiments_1206 && python analyze.py results
   cd ../experiments_1207 && python analyze_1207.py . --ref ../experiments_1206/results/logs --official ../harness_logs/final_cold_30min
   ```
4. HEF 다시 만들기: `python -I hailo/make_calib.py --kitti <KITTI 루트> --out <폴더>/calib_1024.npy` (Windows, 저장소 `.venv`) 뒤 WSL에서 `bash repro_hef.sh <저장소> <폴더>/calib_1024.npy <폴더>` (약 1시간: 양자화 13분, 기본 컴파일 8분, 최적화 max 컴파일 35분). 비교는 `python compare_har.py <원래 build 폴더> <다시 만든 build 폴더>`.

## 파일

| 파일 | 내용 |
|---|---|
| `compare_har.py` | 두 build 폴더의 HAR(안쪽 파일·배열 단위)과 HEF(바이트 단위) 비교 |
| `compare_build_l1.txt`, `compare_optmax.txt` | 위 스크립트 출력 (원래 대 다시 만든 것) |
| `repro_hef.sh` | WSL에서 양자화·컴파일 두 단계를 다시 돌리는 스크립트 |
| `rescore_conditions.sh`, `rescore_conditions.txt` | 사진 조건 예측 14세트 다시 채점과 그 결과 |
| `pi_rebuilt_hef.txt` | 다시 만든 HEF의 Pi 예측·채점 결과 |
