# 12/6 보고서용 추가 실험 결과 (공식 측정 아님)

모든 실험은 공식 측정(12/6 13:27, 콜드)이 끝난 뒤 같은 Pi에서 했다. 하네스는 같은 0.9.2, `--label test`, 캐시가 데워진 상태(웜)다. 제출 시스템 `~/bench`는 읽기만 했고, 바꾼 변형은 `~/exp` 아래 복사본에서 돌렸다.

## 1. 개선 하나씩 더하기 (10분씩, 같은 조건)

| 단계 | 처리율 (장/초) | 지연 중앙값 p50 (ms) | 지연 p99 (ms) | 전처리 | 추론 | 후처리 | 최대 메모리 (MB) | 동시 처리 장수 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| A0 11/27 시스템 (예전 HEF, 전체 OpenCV) | 47.09 | 21.133 | 21.708 | 6.075 | 14.759 | 0.254 | 220.5 | 1.00 |
| A1 + 색 변환을 미리 채운 버퍼에 | 59.26 | 16.788 | 17.244 | 1.748 | 14.767 | 0.281 | 218.0 | 1.00 |
| A2 + 화면 없는 OpenCV | 57.60 | 17.296 | 17.758 | 2.261 | 14.764 | 0.267 | 114.0 | 1.00 |
| A3 + 장치 순서(NHCW) 입력 | 81.57 | 12.222 | 12.628 | 2.281 | 9.627 | 0.290 | 114.2 | 1.00 |
| A4 + 최적화 최대 HEF = 최종 | 84.71 | 11.774 | 12.157 | 2.328 | 9.131 | 0.290 | 116.5 | 1.00 |
| A5 최종 + 2단 파이프라인 (참고) | 107.53 | 12.781 | 12.999 | 2.346 | 9.156 | 0.277 | 118.1 | 1.37 |

앞 단계 대비 p50 변화:
- A1: -4.345 ms, 처리율 +12.16/s
- A2: +0.508 ms, 처리율 -1.65/s
- A3: -5.074 ms, 처리율 +23.97/s
- A4: -0.448 ms, 처리율 +3.14/s
- A5: +1.007 ms, 처리율 +22.82/s
- A0 → A4 전체: p50 21.133 → 11.774 ms (0.56배), 처리율 47.09 → 84.71/s (1.80배)
- A5는 전처리와 NPU를 겹치므로 구간 시간을 더해도 전체가 되지 않는다(그림에서 뺌). 동시 처리 장수 1.37.

## 2. 사진마다 다른 지연 (eval_val 1,000장, 사진 크기·물체 수가 제각각)

- 사진 1000장, 두 번째 바퀴 기준. 전체 지연 p50 11.135 ms, p99 11.704 ms, 최대 11.985 ms, 평균 11.164 ms.
- 사진 한 장의 검출 수: 중앙값 4, 최대 22. 검출 수와 지연의 상관계수 0.879.

| 사진 크기 | 장수 | 지연 p50 (ms) | p99 (ms) |
|---|---:|---:|---:|
| 1242x375 | 810 | 11.138 | 11.702 |
| 1224x370 | 101 | 11.035 | 11.821 |
| 1238x374 | 54 | 11.122 | 11.536 |
| 1241x376 | 35 | 11.267 | 11.514 |

## 3. 최종 시스템을 다른 조건에서

| 조건 | 처리율 (장/초) | p50 (ms) | p99 (ms) | 최대 (ms) | 최대 메모리 (MB) | 변화율 (첫 1분 제외) | 최고 온도 (℃) | 최저 CPU 클럭 (MHz) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 보통 (다른 프로그램 없음) | 84.71 | 11.774 | 12.157 | 12.871 | 116.5 | 1.0003 | 51.8 | 1700 |
| CPU 코어 2개를 다른 프로그램이 100% 사용 | 80.89 | 12.273 | 12.656 | 15.430 | 116.5 | 1.0017 | 60.0 | 2400 |
| CPU 코어 4개 모두 다른 프로그램이 100% 사용 (5분) | 65.17 | 15.585 | 20.118 | 24.367 | 116.5 | 1.0071 | 60.6 | 2400 |
| 점수 임계값 0.001 (정확도 채점 설정, 5분) | 81.07 | 12.197 | 13.307 | 14.169 | 116.6 | 1.0027 | 50.7 | 1700 |
| 60분 연속 | 85.40 | 11.690 | 12.083 | 12.929 | 116.5 | 0.9999 | 52.4 | 1700 |

선언 목표(75장/초, p50 13.3, p99 16.7, 130 MB, 변화율 1.03) 충족: 보통 충족, CPU 코어 2개를 다른 프로그램이 100% 사용 충족, CPU 코어 4개 모두 다른 프로그램이 100% 사용 미달, 점수 임계값 0.001 충족, 60분 연속 충족

## 4. 시작 시간(콜드 스타트) 반복 (캐시 비우기 흉내 5번 + 웜 1번, 1분씩)

| 회차 | 시작 시간 (s) | 최대 메모리 (MB) | 처리율 | p50 (ms) |
|---|---:|---:|---:|---:|
| cold1 | 1.354 | 116.3 | 83.81 | 11.678 |
| cold2 | 1.305 | 116.5 | 83.45 | 11.711 |
| cold3 | 1.355 | 116.3 | 83.63 | 11.682 |
| cold4 | 1.304 | 116.5 | 83.36 | 11.724 |
| cold5 | 1.354 | 116.5 | 83.60 | 11.680 |
| warm | 0.752 | 116.5 | 84.56 | 11.681 |

- 캐시 비운 5번: 평균 1.334 s, 최소 1.304, 최대 1.355 (공식 콜드 측정 1.354 s, 목표 2.0 s).

## 5. NPU만 돌리기 (hailortcli run2, 무작위 입력, Python 전처리·후처리 없음)

| 배치 | 처리율 (장/초, 15초, 여러 장 겹쳐 보냄) | NPU 칩 처리 시간 (ms, 한 번에 한 묶음) | HailoRT 전체 지연 (ms, 한 묶음) | 한 장당 전체 지연 (ms) |
|---:|---:|---:|---:|---:|
| 1 | 209.5 | 4.30 | 13.18 | 13.18 |
| 2 | 210.0 | 4.30 | 15.44 | 7.72 |
| 4 | 209.4 | 4.30 | 20.32 | 5.08 |
| 8 | 209.4 | 4.31 | 30.15 | 3.77 |

- 지연 측정(`--measure-latency`)을 켜면 run2는 한 번에 한 묶음씩 보내고 처리율을 내지 않아서, 처리율은 따로 쟀다.
- 'NPU 칩 처리 시간'은 칩 안에서 걸린 시간, '전체 지연'은 HailoRT가 입력을 받아 상자 정리(NMS)까지 끝낸 시간이다. 무작위 입력은 실제 사진보다 상자 후보가 많을 수 있어 전체 지연은 참고값이다.
- Hailo-10H에서는 `hailortcli run`(run_extra.sh 8단계)이 지원되지 않고, `raw_async`(장치 스트림만), `--measure-power`(칩 전력)도 지원되지 않는다는 오류가 났다(로그 그대로 보관).
- 이때 NPU 칩 온도: 평균 50.06 ℃, 최고 51.27 ℃.

## 6. Pi 보드 전력 (Pi 5 전원 관리 칩 PMIC 읽기, 1초 간격)

| 상태 | 평균 전력 (W) | 최저~최고 (W) | 처리율 (장/초) | 한 장당 에너지 (mJ) | 쉴 때 대비 늘어난 몫 (mJ/장) |
|---|---:|---:|---:|---:|---:|
| 쉴 때 (아무것도 안 돌림) | 1.47 | 1.28~1.84 | - | - | - |
| 최종 시스템 (한 장씩) | 2.05 | 1.35~4.24 | 85.12 | 24.1 | 6.9 |
| 2단 파이프라인 (참고) | 2.32 | 1.42~4.46 | 107.27 | 21.6 | 8.0 |

- PMIC는 Pi 본체(SoC·메모리·입출력) 전원 줄만 잰다. NPU 카드(M.2)의 전력은 들어가지 않으므로 'Pi 쪽 CPU 부담'의 비교로만 쓴다. 측정 시작 15초·끝 5초는 하네스 시작·종료라서 뺐다.

## 실행 기록 (Pi progress.log)

```
2026-12-06 15:12:15 audio services: inactive inactive inactive
2026-12-06 15:12:15 start abl_a0_1127system_10min (/home/pleaseye/exp/a0, 10 min)
2026-12-06 15:22:16 end   abl_a0_1127system_10min exit 0 |  처리율 47.0944 /s| 지연 p50/p99 21.133 / 21.708 ms| 콜드 스타트 1.554 s| 피크 메모리 220.5 MB| 프로세스 수 1개 (피크 메모리는 그룹 합)
2026-12-06 15:23:16 start abl_a1_cvt_10min (/home/pleaseye/exp/a1, 10 min)
2026-12-06 15:33:17 end   abl_a1_cvt_10min exit 0 |  처리율 59.2554 /s| 지연 p50/p99 16.788 / 17.244 ms| 콜드 스타트 1.554 s| 피크 메모리 218.0 MB| 프로세스 수 1개 (피크 메모리는 그룹 합)
2026-12-06 15:34:17 start abl_a2_cvt_headless_10min (/home/pleaseye/exp/a2, 10 min)
2026-12-06 15:44:18 end   abl_a2_cvt_headless_10min exit 0 |  처리율 57.6042 /s| 지연 p50/p99 17.296 / 17.758 ms| 콜드 스타트 0.752 s| 피크 메모리 114.0 MB| 프로세스 수 1개 (피크 메모리는 그룹 합)
2026-12-06 15:45:18 start abl_a3_nhcw_oldhef_10min (/home/pleaseye/exp/a3, 10 min)
2026-12-06 15:55:19 end   abl_a3_nhcw_oldhef_10min exit 0 |  처리율 81.5735 /s| 지연 p50/p99 12.222 / 12.628 ms| 콜드 스타트 0.703 s| 피크 메모리 114.2 MB| 프로세스 수 1개 (피크 메모리는 그룹 합)
2026-12-06 15:56:19 start abl_a4_final_10min (/home/pleaseye/bench, 10 min)
2026-12-06 16:06:19 end   abl_a4_final_10min exit 0 |  처리율 84.7086 /s| 지연 p50/p99 11.774 / 12.157 ms| 콜드 스타트 0.752 s| 피크 메모리 116.5 MB| 프로세스 수 1개 (피크 메모리는 그룹 합)
2026-12-06 16:07:19 start diverse_latency
2026-12-06 16:08:06 end   diverse_latency exit 0
2026-12-06 16:09:06 start 2 CPU burners
2026-12-06 16:09:06 start load2cores_final_10min (/home/pleaseye/bench, 10 min)
2026-12-06 16:19:07 end   load2cores_final_10min exit 0 |  처리율 80.8881 /s| 지연 p50/p99 12.273 / 12.656 ms| 콜드 스타트 0.752 s| 피크 메모리 116.5 MB| 프로세스 수 1개 (피크 메모리는 그룹 합)
2026-12-06 16:20:07 stopped CPU burners
2026-12-06 16:20:07 start cold_sim_repeat
2026-12-06 16:26:19 end   cold_sim_repeat exit 0
2026-12-06 16:27:19 start final_60min (/home/pleaseye/bench, 60 min)
2026-12-06 17:27:22 end   final_60min exit 0 |  처리율 85.4028 /s| 지연 p50/p99 11.69 / 12.083 ms| 콜드 스타트 0.753 s| 피크 메모리 116.5 MB| 프로세스 수 1개 (피크 메모리는 그룹 합)
2026-12-06 17:28:22 ALL DONE
2026-12-06 17:38:56 extra: audio services: inactive inactive inactive
2026-12-06 17:38:56 start abl_a5_final_pipe_10min (/home/pleaseye/exp/a5, 10 min)
2026-12-06 17:48:57 end   abl_a5_final_pipe_10min exit 0 |  처리율 107.5297 /s| 지연 p50/p99 12.781 / 12.999 ms| 콜드 스타트 0.753 s| 피크 메모리 118.1 MB| 프로세스 수 1개 (피크 메모리는 그룹 합)
2026-12-06 17:49:57 start conf0001_final_5min (/home/pleaseye/exp/a6, 5 min)
2026-12-06 17:54:58 end   conf0001_final_5min exit 0 |  처리율 81.0737 /s| 지연 p50/p99 12.197 / 13.307 ms| 콜드 스타트 0.752 s| 피크 메모리 116.6 MB| 프로세스 수 1개 (피크 메모리는 그룹 합)
2026-12-06 17:55:58 start hailortcli batch 1
2026-12-06 17:55:58 end   hailortcli batch 1 exit 6 | 
2026-12-06 17:56:13 start hailortcli batch 2
2026-12-06 17:56:13 end   hailortcli batch 2 exit 6 | 
2026-12-06 17:56:28 start hailortcli batch 4
2026-12-06 17:56:28 end   hailortcli batch 4 exit 6 | 
2026-12-06 17:56:43 start hailortcli batch 8
2026-12-06 17:56:43 end   hailortcli batch 8 exit 6 | 
2026-12-06 17:56:58 start hailortcli power probe
2026-12-06 17:56:58 end   hailortcli power probe exit 6 | [HailoRT CLI] [error] CHECK failed - The "run" command is not supported for this device type! Use "run2" instead.
2026-12-06 17:57:28 start power idle (3 min)
2026-12-06 18:00:28 end   power idle
2026-12-06 18:00:28 start power_sync_3min (/home/pleaseye/bench, 3 min)
2026-12-06 18:03:29 end   power_sync_3min exit 0 |  처리율 85.1181 /s| 지연 p50/p99 11.688 / 12.109 ms| 콜드 스타트 0.752 s| 피크 메모리 116.5 MB| 프로세스 수 1개 (피크 메모리는 그룹 합)
2026-12-06 18:04:29 start power_pipe_3min (/home/pleaseye/exp/a5, 3 min)
2026-12-06 18:07:30 end   power_pipe_3min exit 0 |  처리율 107.2749 /s| 지연 p50/p99 12.766 / 13.247 ms| 콜드 스타트 0.752 s| 피크 메모리 118.0 MB| 프로세스 수 1개 (피크 메모리는 그룹 합)
2026-12-06 18:08:30 start 4 CPU burners
2026-12-06 18:08:30 start load4cores_final_5min (/home/pleaseye/bench, 5 min)
2026-12-06 18:13:31 end   load4cores_final_5min exit 0 |  처리율 65.1719 /s| 지연 p50/p99 15.585 / 20.118 ms| 콜드 스타트 0.959 s| 피크 메모리 116.5 MB| 프로세스 수 3개 (피크 메모리는 그룹 합)
2026-12-06 18:13:31 stopped CPU burners
2026-12-06 18:13:31 EXTRA DONE
2026-12-06 18:22:36 start hailortcli2_full_b1
2026-12-06 18:22:56 end   hailortcli2_full_b1 exit 0 | yolo11n_kitti: hw latency: 4.30 ms | overall latency: 13.19 ms|yolo11n_kitti: hw latency: 4.30 ms | overall latency: 13.19 ms|yolo11n_kitti: hw latency: 4.30 ms | overall latency: 13.19 ms|yolo11n_kitti: hw latency: 4.30 ms | overall latency: 13.18 ms
2026-12-06 18:23:06 start hailortcli2_full_b2
2026-12-06 18:23:27 end   hailortcli2_full_b2 exit 0 | yolo11n_kitti: hw latency: 4.30 ms | overall latency: 15.43 ms|yolo11n_kitti: hw latency: 4.30 ms | overall latency: 15.43 ms|yolo11n_kitti: hw latency: 4.30 ms | overall latency: 15.44 ms|yolo11n_kitti: hw latency: 4.30 ms | overall latency: 15.44 ms
2026-12-06 18:23:37 start hailortcli2_full_b4
2026-12-06 18:23:57 end   hailortcli2_full_b4 exit 0 | yolo11n_kitti: hw latency: 4.30 ms | overall latency: 20.33 ms|yolo11n_kitti: hw latency: 4.30 ms | overall latency: 20.33 ms|yolo11n_kitti: hw latency: 4.30 ms | overall latency: 20.33 ms|yolo11n_kitti: hw latency: 4.30 ms | overall latency: 20.32 ms
2026-12-06 18:24:07 start hailortcli2_full_b8
2026-12-06 18:24:28 end   hailortcli2_full_b8 exit 0 | yolo11n_kitti: hw latency: 4.31 ms | overall latency: 30.15 ms|yolo11n_kitti: hw latency: 4.31 ms | overall latency: 30.14 ms|yolo11n_kitti: hw latency: 4.31 ms | overall latency: 30.15 ms|yolo11n_kitti: hw latency: 4.31 ms | overall latency: 30.15 ms
2026-12-06 18:24:38 start hailortcli2_raw_b1
2026-12-06 18:24:38 end   hailortcli2_raw_b1 exit 7 | [HailoRT] [error] CHECK_SUCCESS failed with status=HAILO_NOT_IMPLEMENTED(7) - Failed to get default streams interface|[HailoRT CLI] [error] CHECK_SUCCESS failed with status=HAILO_NOT_IMPLEMENTED(7)|[HailoRT CLI] [error] CHECK_SUCCESS failed with status=HAILO_NOT_IMPLEMENTED(7)|[HailoRT CLI] [error] CHECK_SUCCESS failed with status=HAILO_NOT_IMPLEMENTED(7)
2026-12-06 18:24:48 start hailortcli2_power
2026-12-06 18:24:48 end   hailortcli2_power exit 6 | [HailoRT CLI] [error] CHECK failed - Power measurement not supported. Disable the measure-power option|[HailoRT CLI] [error] CHECK_SUCCESS failed with status=HAILO_INVALID_OPERATION(6)
2026-12-06 18:24:58 start hailortcli2_temp
2026-12-06 18:25:14 end   hailortcli2_temp exit 0 | yolo11n_kitti: fps: 202.46|	Minimum chip temperature: 46.27 C|	Average chip temperature: 50.67 C|	Maximum chip temperature: 51.78 C
2026-12-06 18:25:24 RUN2 DONE
2026-12-06 18:26:27 start hailortcli2_fps_b1
2026-12-06 18:26:42 end   hailortcli2_fps_b1 exit 0 | yolo11n_kitti: fps: 209.46
2026-12-06 18:26:52 start hailortcli2_fps_b2
2026-12-06 18:27:08 end   hailortcli2_fps_b2 exit 0 | yolo11n_kitti: fps: 209.97
2026-12-06 18:27:18 start hailortcli2_fps_b4
2026-12-06 18:27:33 end   hailortcli2_fps_b4 exit 0 | yolo11n_kitti: fps: 209.38
2026-12-06 18:27:43 start hailortcli2_fps_b8
2026-12-06 18:27:59 end   hailortcli2_fps_b8 exit 0 | yolo11n_kitti: fps: 209.33
2026-12-06 18:28:09 RUN2 FPS DONE
```
