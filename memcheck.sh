#!/bin/bash
cd ~/doorbell
rm -f -- ./=
for G in 0 1; do
  echo "##### GATE=$G"
  GATE=$G nohup python3 main.py /dev/video0 > /tmp/app$G.log 2>&1 &
  APP=$!
  sleep 25
  ps -o pid,rss,vsz,pcpu,nlwp -p $APP
  free -m | sed -n 2p
  echo "temp $(cat /sys/class/thermal/thermal_zone0/temp)"
  sleep 15
  grep -E "VmHWM|VmPeak" /proc/$APP/status
  grep -E "^Pss:" /proc/$APP/smaps_rollup
  grep GATE /tmp/app$G.log | tail -3
  kill $APP; sleep 3
done
