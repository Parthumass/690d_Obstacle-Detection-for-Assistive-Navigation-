#!/bin/bash
cd ~/doorbell
phase() {
  printf '\a'
  echo ""
  echo "=== NEXT: $2 (starts in 8 s) ==="
  sleep 8
  printf '\a'
  echo ">>> GO: $2"
  python3 record.py data/$1 40
}
phase still "SIT IN FRAME, barely move. A bottle or chair visible is good"
phase busy  "WALK IN AND OUT, hold up objects, have someone else step in"
phase pan   "SLOWLY TURN THE CAMERA side to side, like a wearable"
echo ""
echo "Recording done. Running the model on the frames, this takes a few minutes."
for d in still busy pan; do
  python3 replay.py data/$d 2>&1 | grep -v "^model"
done
