#!/usr/bin/env bash
# One config = one server lifetime: start engine -> wait ready -> benchmark -> stop engine.
# Run from the harness venv; the engine runs in ITS OWN venv, given via ENGINE_VENV.
#
#   ENGINE=vllm   LABEL=bf16 MODEL=Qwen/Qwen2.5-7B-Instruct ENGINE_VENV=~/venvs/vllm   ./scripts/sweep.sh
#   ENGINE=sglang LABEL=bf16 MODEL=Qwen/Qwen2.5-7B-Instruct ENGINE_VENV=~/venvs/sglang ./scripts/sweep.sh
#   ENGINE=vllm   LABEL=awq  MODEL=Qwen/Qwen2.5-7B-Instruct-AWQ ENGINE_VENV=... ./scripts/sweep.sh
#   prefix scenario: PREFIX_TOKENS=1024 PREFIX_GROUPS=8 LABEL=prefix-on  (then LABEL=prefix-off SERVER_FLAGS="--no-enable-prefix-caching")
#
# Env: ENGINE LABEL MODEL ENGINE_VENV (required) | WORKLOAD=chat LEVELS=1,2,4,8,16,32 DURATION=120 REPEATS=3
#      SLO_TTFT=1.0 SLO_TPOT=0.05 PREFIX_TOKENS=0 PREFIX_GROUPS=1 SERVER_FLAGS="" RESULTS=results
set -euo pipefail
: "${ENGINE:?vllm|sglang}" "${LABEL:?e.g. bf16}" "${MODEL:?}" "${ENGINE_VENV:?path to engine venv}"
HERE="$(cd "$(dirname "$0")" && pwd)"
WORKLOAD="${WORKLOAD:-chat}"; LEVELS="${LEVELS:-1,2,4,8,16,32}"; DURATION="${DURATION:-120}"; REPEATS="${REPEATS:-3}"
SLO_TTFT="${SLO_TTFT:-1.0}"; SLO_TPOT="${SLO_TPOT:-0.05}"; RESULTS="${RESULTS:-results}"
PREFIX_TOKENS="${PREFIX_TOKENS:-0}"; PREFIX_GROUPS="${PREFIX_GROUPS:-1}"; SERVER_FLAGS="${SERVER_FLAGS:-}"
case "$ENGINE" in
  vllm)   PORT="${PORT:-8000}";  RESET=/reset_prefix_cache ;;
  sglang) PORT="${PORT:-30000}"; RESET=/flush_cache ;;
  *) echo "ENGINE must be vllm or sglang" >&2; exit 2 ;;
esac
export PORT
mkdir -p "$RESULTS"
LOG="$RESULTS/${ENGINE}_${LABEL}_server.log"

# shellcheck disable=SC1091
( source "$ENGINE_VENV/bin/activate" && exec "$HERE/serve_${ENGINE}.sh" $SERVER_FLAGS ) >"$LOG" 2>&1 &
SERVER_PID=$!
trap 'kill $SERVER_PID 2>/dev/null || true; wait $SERVER_PID 2>/dev/null || true' EXIT

echo "waiting for $ENGINE on :$PORT (log: $LOG)"
for _ in $(seq 1 180); do                       # up to 30 min: first run downloads weights
  curl -sf "http://localhost:$PORT/v1/models" >/dev/null && break
  kill -0 $SERVER_PID 2>/dev/null || { echo "server died, see $LOG" >&2; tail -20 "$LOG" >&2; exit 1; }
  sleep 10
done
curl -sf "http://localhost:$PORT/v1/models" >/dev/null || { echo "server never became ready" >&2; exit 1; }

for rep in $(seq 1 "$REPEATS"); do
  python -m bench.cli --base-url "http://localhost:$PORT" --model "$MODEL" --engine "$ENGINE" --label "$LABEL" \
    --workload "$WORKLOAD" --mode open --levels "$LEVELS" --duration "$DURATION" --seed "$rep" \
    --prefix-tokens "$PREFIX_TOKENS" --prefix-groups "$PREFIX_GROUPS" \
    --slo-ttft "$SLO_TTFT" --slo-tpot "$SLO_TPOT" --reset-cache-path "$RESET" \
    --note "server flags: $SERVER_FLAGS | repeat $rep/$REPEATS" \
    --out "$RESULTS/${ENGINE}_${LABEL}_${WORKLOAD}_rep${rep}"
done
echo "done. Fill docs/RUN_LOG.md, then: python -m bench.report $RESULTS/${ENGINE}_${LABEL}_${WORKLOAD}_rep*"
