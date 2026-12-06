#!/usr/bin/env bash
# Pi: does the NPU stop opening after a long idle? On 12/6 at 15:07 it failed ("Device disconnected while opening
# device", HAILO_DRIVER_OPERATION_FAILED 36) about 1 h after the last use, with nothing in the logs.
# Between probes the NPU is left alone: every 5 min only sysfs files and the temperature are read.
# A probe = hailortcli identify + a 10-s run of ~/bench/run.sh. Probes after idle gaps of 20, 40, 60 and 90 min.
# On a failure it saves the kernel log and stops; the NPU then needs a reboot (the user's job).
#   setsid nohup bash ~/exp/idle_probe.sh > ~/exp/idle_probe.console.log 2>&1 < /dev/null &
set -u
OUT=~/exp/logs/idle_probe
mkdir -p "$OUT"
L=$OUT/idle_probe.log
note() { echo "$(date '+%F %T') $*" | tee -a "$L"; }
DEV=""
for d in /sys/bus/pci/devices/*; do [ "$(cat "$d/vendor" 2>/dev/null)" = "0x1e60" ] && DEV=$d; done
state() {
  echo "runtime=$(cat "$DEV/power/runtime_status" 2>&1) control=$(cat "$DEV/power/control" 2>&1)" \
       "d=$(cat "$DEV/power_state" 2>&1) link=$(cat "$DEV/current_link_speed" 2>&1)/x$(cat "$DEV/current_link_width" 2>&1)" \
       "aspm=$(cat /sys/module/pcie_aspm/parameters/policy 2>&1) $(vcgencmd measure_temp 2>&1)" \
       "hailo_procs=$(pgrep -fc 'hailo|t2bench' 2>/dev/null)"
}
probe() {
  note "probe after $1 min idle | $(state)"
  note "  identify: $(timeout 30 hailortcli fw-control identify 2>&1 | grep -E 'Firmware Version|Architecture|rror' | paste -sd' ')"
  local n
  n=$(cd ~/bench && timeout -s TERM 10 ./run.sh 2> "$OUT/probe_$1.err" | grep -c '^ITER')
  note "  run.sh 10 s: $n ITER | stderr: $(grep -iE 'error|fail|disconnect' "$OUT/probe_$1.err" | head -3 | paste -sd' ')"
  [ "$n" -gt 0 ]
}
note "start | device $DEV | boot $(cat /proc/sys/kernel/random/boot_id) | up $(cut -d' ' -f1 /proc/uptime) s"
note "driver params: $(for f in /sys/module/hailo1x_pci/parameters/*; do printf '%s=%s ' "$(basename "$f")" "$(cat "$f" 2>&1)"; done)"
probe 0 || { note "NPU already failing at start"; exit 1; }
for gap in 20 40 60 90; do
  for ((i = 5; i <= gap; i += 5)); do
    sleep 300
    note "idle $i/$gap min | $(state)"
  done
  if ! probe "$gap"; then
    note "FAILED after $gap min idle. Kernel log of the last $((gap + 10)) min:"
    journalctl -k --since "-$((gap + 10)) min" --no-pager >> "$L" 2>&1
    exit 2
  fi
done
note "ALL OK: the NPU opened after every idle gap (20, 40, 60, 90 min)"
