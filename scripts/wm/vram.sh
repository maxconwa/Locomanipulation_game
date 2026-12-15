#!/usr/bin/env bash
# Peak GPU memory of the world-model collector (scripts/wm/collect.py, writing chunks) per env count, sampled with
# nvidia-smi every 0.5 s (the whole GPU's used memory: run it with nothing else on the GPU).
#   bash scripts/wm/vram.sh [512 1024 2048 4096]
# Prints "num_envs peak_MiB env-steps/s"; logs in /home/max/wm_data/vram/.
set -u
OUT=/home/max/wm_data/vram
mkdir -p "$OUT"
COUNTS=${@:-512 1024 2048 4096}
base=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1)
echo "baseline used: ${base} MiB"
for n in $COUNTS; do
  tmp="$OUT/tmp_$n"
  python scripts/wm/collect.py --headless --num_envs "$n" --steps 150 --chunk_steps 50 --noise_off --out "$tmp" \
    > "$OUT/collect_$n.log" 2>&1 &
  pid=$!
  peak=0
  while kill -0 "$pid" 2>/dev/null; do
    used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1)
    [ "$used" -gt "$peak" ] && peak=$used
    sleep 0.5
  done
  rate=$(grep -o "[0-9]* env-steps/s" "$OUT/collect_$n.log" | tail -1)
  echo "$n ${peak} MiB ${rate}" | tee -a "$OUT/vram.txt"
  rm -rf "$tmp"
done
