#!/usr/bin/env bash
# Usage: MODEL=Qwen/Qwen2.5-7B-Instruct ./scripts/serve_sglang.sh [extra sglang flags...]
# Run inside the SGLang virtualenv. PIN the version (pip install sglang==X.Y.Z) and record it in docs/RUN_LOG.md.
# Flag names change between releases: check `python -m sglang.launch_server --help` for the version you pin.
set -euo pipefail
: "${MODEL:?set MODEL}"
exec python -m sglang.launch_server --model-path "$MODEL" --port "${PORT:-30000}" \
  --context-length "${MAX_LEN:-8192}" --mem-fraction-static "${MEM_FRAC:-0.88}" \
  --dtype "${DTYPE:-bfloat16}" --random-seed 0 --enable-metrics "$@"
# Controls to vary ONE at a time (see README):
#   prefix cache off : add --disable-radix-cache   (radix cache is on by default)
#   FP8 on the fly   : add --quantization fp8
#   AWQ / GPTQ-Int4  : set MODEL to the pre-quantised checkpoint
