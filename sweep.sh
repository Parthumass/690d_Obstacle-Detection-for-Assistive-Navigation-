#!/bin/bash
label=$1
for cfg in "0 4" "1 2" "1 4" "1 8" "1 12"; do
  set -- $cfg
  GATE=$1 GATE_THR=$2 timeout 27 python3 main.py /dev/video0 2>&1 | grep "GATE" | tail -n +2 | \
  awk -v l="$label" -v g=$1 -v t=$2 '{for(i=1;i<=NF;i++){if($i ~ /^skip=/){sub("skip=","",$i);sub("%","",$i);s+=$i} if($i ~ /^run_rate=/){sub("run_rate=","",$i);sub("/s","",$i);r+=$i} if($i ~ /^cpu=/){sub("cpu=","",$i);sub("%\\(of","",$i);c+=$i}} n++} END{printf "%s gate=%s thr=%s skip=%.0f%% run_rate=%.1f/s cpu=%.0f%%\n", l,g,t,s/n,r/n,c/n}'
  sleep 2
done
