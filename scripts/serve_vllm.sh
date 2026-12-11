#!/usr/bin/env bash
# Usage: MODEL=Qwen/Qwen2.5-7B-Instruct ./scripts/serve_vllm.sh [extra vllm flags...]
# Run inside the vLLM virtualenv. PIN the version (pip install vllm==X.Y.Z) and record it in docs/RUN_LOG.md.
# Flag names change between releases: check `vllm serve --help` for the version you pin.
set -euo pipefail
: "${MODEL:?set MODEL}"
exec vllm serve "$MODEL" --port "${PORT:-8000}" \
  --max-model-len "${MAX_LEN:-8192}" --gpu-memory-utilization "${GPU_UTIL:-0.90}" \
  --dtype "${DTYPE:-bfloat16}" --seed 0 "$@"
# Controls to vary ONE at a time (see README):
#   prefix cache off : add --no-enable-prefix-caching   (default differs by version, set it explicitly)
#   FP8 on the fly   : add --quantization fp8   (needs Ada/Hopper for full speedup)
#   AWQ / GPTQ-Int4  : set MODEL to the pre-quantised checkpoint; vLLM autodetects the method
#   metrics          : /metrics is served by default
