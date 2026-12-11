# Experiment plan

One public model: `Qwen/Qwen2.5-7B-Instruct` (and its official `-AWQ` / `-GPTQ-Int4` repos). Synthetic data only.
One GPU type for everything (an A10G/L4 24 GB works for 7B bf16; FP8 speedups need Ada/Hopper, e.g. L4, L40S, H100).
Run order matters: each phase answers a question the next one depends on.

| Phase | Question | Runs | Output |
| --- | --- | --- | --- |
| 0. Harness check | Does the load generator keep up? | `pytest`; one engine, `sched_lag_ms_p99` < 10 ms | go/no-go |
| 1. Baseline | Where is the knee (max rate inside the SLO) for each engine? | `chat` workload, bf16, rates 1..32 req/s, open loop, 3 repeats, vLLM then SGLang | goodput/TTFT/ITL curves, knee per engine |
| 2. Workload shapes | Does the winner change with traffic shape? | same, `rag` (long input) and `decode_heavy` (long output) | per-shape table |
| 3. Prefix cache | How much does shared-prefix reuse help, and does each engine really hit? | `--prefix-tokens 1024 --prefix-groups 8`, cache on vs off, both engines | TTFT delta + cache-hit ratio from `/metrics` |
| 4. Quantisation | Cost/benefit of FP8 vs AWQ vs GPTQ-Int4 vs bf16 | same workload, one engine at a time, plus `scripts/quality_check.sh` for each | speed table AND accuracy table |
| 5. Closed-loop view | How different does the story look at fixed concurrency? | `--mode closed --levels 1,4,16,64` | one figure showing why open loop matters |
| 6. Write-up | Honest conclusions | `python -m bench.report ...`, fill the failure log | blog / README results |

## Rules for each comparison
- Change ONE variable. Everything else (GPU, model revision, max length, seed, SLO, cache setting) identical.
- 3 repeats with seeds 1, 2, 3 (`sweep.sh` does this). Same seeds for both engines, so both see the same requests.
  Report the spread, not just the best run.
- Quantisation: pre-quantised checkpoints differ in more than precision (calibration data, group size). State which checkpoint you used.
  FP8 can be done on the fly (`--quantization fp8`) or with a pre-quantised checkpoint; say which.
- Any row where `length_mismatch > 0`, errors > 0, or scheduler lag > 10 ms is flagged by `bench.report` and excluded from claims.

## Chosen defaults (change only with a reason, and log it)
- SLO: TTFT <= 1.0 s and TPOT <= 50 ms/token (about 20 tok/s per user). These are illustrative, not universal; state them next to every goodput number.
- Warmup: 16 requests, discarded (more if many prefix groups; the runner handles it).
- Sampling: temperature 0, `ignore_eos` so output length is fixed by the workload, not by the model.

## Failure modes to look for and record in docs/RUN_LOG.md
These are things that commonly go wrong; they are hypotheses to watch for, not results:
- OOM at load or mid-run when `max-model-len` / memory fraction is too high for the long-context workload.
- Engine flag renamed between releases (script fails on start): record the exact version and flag.
- Prefix cache enabled by default in one engine and not the other, so an "unfair" comparison.
- Quantised checkpoint loads but a kernel is unsupported on the GPU architecture (silent fallback to a slow path).
- Load generator becomes the bottleneck at high rates (visible as scheduler lag).
- Engine accepts the request but returns fewer tokens than asked (stop token handling), invalidating throughput.
- Thermal/clock throttling or noisy neighbours on cloud GPUs between repeats.
