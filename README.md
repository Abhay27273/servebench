# llm-bench: reproducible vLLM vs SGLang serving benchmarks

Open-loop load generator for OpenAI-compatible `/v1/completions` streaming endpoints.
Measures TTFT, TPOT, inter-token latency, throughput and goodput under a fixed arrival rate.

> Status: harness, reporting and sweep scripts validated against a mock server only (13 tests). No engine results yet. Do not cite `mock_server` numbers.
> The experiment order and the rules for each comparison are in [docs/EXPERIMENTS.md](docs/EXPERIMENTS.md).

## Quickstart

```bash
pip install -r requirements.txt
python -m pytest -q                      # 13 tests, ~10 s, no GPU needed

# 1. in the engine's own venv, on the GPU box:
MODEL=Qwen/Qwen2.5-7B-Instruct ./scripts/serve_vllm.sh          # port 8000
# 2. from the harness venv:
python -m bench.cli --base-url http://localhost:8000 --model Qwen/Qwen2.5-7B-Instruct \
  --engine vllm --label bf16 --workload chat --mode open --levels 1,2,4,8,16 \
  --duration 120 --slo-ttft 1.0 --slo-tpot 0.05 --out results/vllm_bf16 --note "vllm==X.Y.Z, A10G"
```

One config, full automation (starts the server, waits, runs 3 seeded repeats, stops it):

```bash
ENGINE=vllm LABEL=bf16 MODEL=Qwen/Qwen2.5-7B-Instruct ENGINE_VENV=~/venvs/vllm ./scripts/sweep.sh
python -m bench.report results/vllm_bf16_chat_rep1 results/sglang_bf16_chat_rep1 --out report/   # table, CSV, PNGs, warnings
```

Closed loop: `--mode closed --levels 1,4,16,64 --num-requests 300` (levels = concurrency).
Output per level: `<label>_<mode>_<level>.jsonl` (raw per-request), `metrics_*.txt` (engine `/metrics` snapshots),
and one `summary.json` with config, environment and all level summaries.

## Methodology (what makes the numbers defensible)

- **Open loop.** Requests arrive on a seeded Poisson schedule regardless of how slow the server is, so queueing shows up in TTFT.
  Closed loop (fixed concurrency) hides overload by slowing the client down; use it only as a secondary view.
- **No client-side cap.** The connector has `limit=0`; otherwise open loop silently becomes closed loop. `sched_lag_ms_p99` in each summary shows
  how late the generator sent requests. If it exceeds ~10 ms, the client is the bottleneck: move it to another machine or lower the rate.
- **Fixed output length.** Requests set `ignore_eos`; `length_mismatch` counts requests where the engine returned a different token count. It must be 0
  before comparing engines.
- **Exact input length.** Prompts are token-ID lists (random IDs in `[1000, 30000)`), so both engines see identical inputs with no tokenizer effects.
  Limitation: gibberish text is not representative for speculative decoding.
- **Warmup excluded.** `--warmup N` requests run first and are discarded. With shared prefixes, warmup touches every prefix group.
- **Wall clock** = first send to last completion, including drain. **Goodput** = successful requests meeting BOTH `--slo-ttft` and `--slo-tpot`, per wall second.
- **Determinism.** Workloads, arrival times and sampling (temperature 0) are seeded. Pass `--reset-cache-path` (`/reset_prefix_cache` on vLLM,
  `/flush_cache` on SGLang, check your version) so each level starts from the same cache state.

## Fair-comparison checklist (change ONE variable per comparison)

Same GPU and host, same model weights and revision, same `max-model-len`, same dtype, same sampling, same prefix-cache setting, same SLOs,
engines in separate venvs, versions pinned and logged in `docs/RUN_LOG.md`. Re-run each config at least 3 times and report the spread.
Quantisation comparisons also need a quality check (e.g. a small `lm-eval` subset); a speedup without it is not a result.

## Scenarios

| Scenario | How |
| --- | --- |
| Baseline sweep | `--workload chat --levels 1,2,4,8,...` until goodput stops rising (the knee) |
| Long-context RAG | `--workload rag` |
| Decode-heavy | `--workload decode_heavy` |
| Prefix-cache hit | `--prefix-tokens 1024 --prefix-groups 8` (use a multiple of 16), then same run with the cache disabled on the server |
| Quantisation | bf16 vs FP8 vs AWQ vs GPTQ-Int4, same everything else |

Confirm cache hits from the `/metrics` snapshots (before/after deltas), not from the flag.

## Layout

`bench/workloads.py` seeded lengths and prefixes · `client.py` streaming client · `runner.py` open/closed loop · `metrics.py` summaries
· `env.py` environment capture · `cli.py` sweep driver · `mock_server.py` harness test double · `scripts/` serve commands · `docs/RUN_LOG.md` provenance and failure log
