#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."

output="${YOLO_BENCH_OUTPUT:-outputs/bench/matrix}"
mkdir -p "$output"
output="$(cd "$output" && pwd)"
export OMP_NUM_THREADS=4
export TORCHINDUCTOR_COMPILE_THREADS="${TORCHINDUCTOR_COMPILE_THREADS:-4}"
bench_device="${YOLO_BENCH_DEVICE:-cuda:0}"
failed=0

for model in yolo26n yolo11n yolov8n yolov10n yoloe-26n; do
  for mode in eager compile reduce-overhead; do
    for round in 1 2 3; do
      stem="$model-$mode-$round"
      if ! TORCHINDUCTOR_CACHE_DIR="$output/inductor/$model/$mode" \
        poetry run python scripts/benchmark.py "data-bin/models/$model" \
          data-bin/checkpoints/bus.jpg data-bin/checkpoints/zidane.jpg \
          --device "$bench_device" --runner "$mode" --output "$output/$stem.json" \
          >"$output/$stem.log" 2>&1; then
        failed=1
        tail -25 "$output/$stem.log"
        continue
      fi
      tail -1 "$output/$stem.log"
    done
  done
done
exit "$failed"
