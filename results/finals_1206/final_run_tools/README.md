# 최종 측정 보조 스크립트

모두 PC00의 Git Bash에서 Pi로 SSH 키 접속(`pleaseye@pleaseye-pi.local`)이 된다는 전제로 쓴 것이다.

| 파일 | 하는 일 |
|---|---|
| `cold_start_waiter_final.sh <이전 boot_id> [최대대기초] [폴링초]` | Pi가 재부팅되면(boot_id가 바뀌면) 부팅 121초 뒤까지 기다렸다가 공식 조건 30분 측정을 Pi에서 시작한다. 출력 폴더는 `~/logs/final_cold_30min`이고, 이미 있거나 하네스가 돌고 있으면 시작하지 않는다. 오디오 서비스(pipewire·pipewire-pulse·wireplumber)도 멈춘다. |
| `cold_sim_pi.py` | 페이지 캐시를 비운 뒤(posix_fadvise) 1분 하네스로 콜드 스타트를 어림한다. 공식 기록이 아니다. |
| `cold_steps_pi.py` | 캐시를 비운 상태에서 시작 단계별 시간(numpy, cv2, 백엔드, 프레임 읽기, 웜업)을 잰다. |

`<이전 boot_id>`는 재부팅 전에 `ssh pleaseye@pleaseye-pi.local cat /proc/sys/kernel/random/boot_id`로 얻는다. 스크립트를 먼저 띄운 뒤 Pi 담당자가 `ssh -t pleaseye@pleaseye-pi.local "sudo reboot"`로 재부팅한다.
