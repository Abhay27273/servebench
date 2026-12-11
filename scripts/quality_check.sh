#!/usr/bin/env bash
# Quality gate for quantisation: a speedup is only a result if accuracy is still acceptable.
# Needs a RUNNING server (any engine) and `pip install lm-eval` in the harness venv.
#   BASE_URL=http://localhost:8000 MODEL=Qwen/Qwen2.5-7B-Instruct-AWQ OUT=results/quality_awq ./scripts/quality_check.sh
# Run the same command for bf16 and each quantised model; compare the scores. Check `lm_eval --help` for your version.
set -euo pipefail
: "${BASE_URL:?}" "${MODEL:?}" "${OUT:?}"
lm_eval --model local-completions \
  --model_args "model=$MODEL,base_url=$BASE_URL/v1/completions,num_concurrent=8,tokenized_requests=False" \
  --tasks "${TASKS:-gsm8k}" --limit "${LIMIT:-250}" --seed 0 --output_path "$OUT"
