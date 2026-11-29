#!/bin/sh
set -eu
root=$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)
sdk=${VIPLITE_LIB_DIR:-/home/radxa/ai-sdk/viplite-tina/lib/aarch64-none-linux-gnu/v2.0}
assets=${FLOOR_MODEL:-"$root/models/floor_256.onnx"}
output=${RUN_OUTPUT:-"$root/results/run-$(date +%Y%m%d-%H%M%S)"}
export LD_LIBRARY_PATH="$sdk:/usr/local/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
exec python3 "$root/pipeline.py" --base "$root/runtime" --model "$assets" \
  --stereo full --output "$output" "$@"
