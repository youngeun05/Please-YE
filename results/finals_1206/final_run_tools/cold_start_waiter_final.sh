#!/usr/bin/env bash
# Wait for the Pi to reboot (boot_id changes), wait until 2 min after boot, then start the
# official-condition cold 30-min harness 0.9.2 run on the NPU (run.sh, the NPU version since 11/28), FINAL system (resize letterbox + NHCW input, headless OpenCV), detached on the Pi.
#   cold_start_waiter.sh <old_boot_id> [max_wait_s=3600] [poll_s=10]
OLD="$1"
MAX_WAIT="${2:-3600}"
POLL="${3:-10}"
PI=pleaseye@pleaseye-pi.local
SSH=/c/Windows/System32/OpenSSH/ssh.exe
deadline=$(( $(date +%s) + MAX_WAIT ))      # how long to wait for the reboot to happen
echo "waiting for reboot (old boot_id $OLD) since $(date +%T), up to ${MAX_WAIT}s, polling every ${POLL}s"
while :; do
  out=$("$SSH" -o BatchMode=yes -o ConnectTimeout=5 "$PI" 'cat /proc/sys/kernel/random/boot_id; cut -d" " -f1 /proc/uptime' 2>/dev/null)
  bid=$(printf '%s\n' "$out" | sed -n 1p); up=$(printf '%s\n' "$out" | sed -n 2p)
  if [ -n "$bid" ] && [ "$bid" != "$OLD" ]; then
    echo "new boot detected at $(date +%T): boot_id=$bid uptime=${up}s"
    break
  fi
  if [ "$(date +%s)" -gt "$deadline" ]; then echo "TIMEOUT: no reboot within ${MAX_WAIT}s"; exit 2; fi
  sleep "$POLL"
done
wait_s=$(awk -v u="$up" 'BEGIN { w = 121 - u; if (w < 0) w = 0; printf "%d", w }')
echo "sleeping ${wait_s}s so the run starts 2 min after boot (no Pi access meanwhile)"
sleep "$wait_s"
"$SSH" -o BatchMode=yes -o ConnectTimeout=10 "$PI" 'bash -s' <<'EOF'
export XDG_RUNTIME_DIR="${XDG_RUNTIME_DIR:-/run/user/$(id -u)}"
O=~/logs/final_cold_30min
echo "Pi uptime at start: $(cut -d' ' -f1 /proc/uptime)s | $(vcgencmd measure_temp) | load $(cut -d' ' -f1-3 /proc/loadavg)"
grep -m1 HARNESS_VERSION ~/t2bench.py
if pgrep -af "python3 .*t2bench.py --run"; then echo "harness already running - abort"; exit 3; fi
if [ -e "$O" ]; then echo "out dir exists - abort"; exit 3; fi
systemctl --user stop pipewire pipewire-pulse wireplumber 2>/dev/null
echo "audio services: $(systemctl --user is-active pipewire pipewire-pulse wireplumber 2>&1 | paste -sd' ')"
cd ~/bench
setsid nohup python3 ~/t2bench.py --run ./run.sh --minutes 30 --out "$O" --team 영은아부탁해 --label cold \
  > ~/logs/final_cold_30min.console.log 2>&1 < /dev/null &
echo "harness pid: $!  started on Pi: $(date '+%F %T')"
sleep 8
echo "---- console so far ----"; cat ~/logs/final_cold_30min.console.log
echo "ITER lines after 8 s: $(grep -c '^ITER ' "$O/child_stdout.log" 2>/dev/null)"
EOF
