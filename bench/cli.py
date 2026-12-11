"""Sweep CLI. Example:
  python -m bench.cli --base-url http://localhost:8000 --model Qwen/Qwen2.5-7B-Instruct \
      --engine vllm --label bf16 --workload chat --mode open --levels 1,2,4,8 --duration 60 --out results/vllm_bf16
"""
from __future__ import annotations

import argparse
import dataclasses
import json
import time
from pathlib import Path

from .env import collect_env, scrape_metrics
from .metrics import summarise
from .runner import RunConfig, run


def _fmt(s):
    t, p, i = s["ttft_ms"], s["tpot_ms"], s["itl_ms"]
    return (f"ok {s['n_ok']}/{s['n_requests']}  req/s {s['req_per_s']:.2f}  out tok/s {s['output_tok_per_s']:.0f}  "
            f"goodput {s['goodput_req_per_s']:.2f}  TTFT p50/p99 {t['p50']:.0f}/{t['p99']:.0f} ms  "
            f"TPOT p50/p99 {p['p50']:.1f}/{p['p99']:.1f} ms  ITL p99 {i['p99']:.1f} ms  lag p99 "
            f"{s['sched_lag_ms_p99'] if s['sched_lag_ms_p99'] is None else round(s['sched_lag_ms_p99'], 1)} ms  "
            f"len-mismatch {s['length_mismatch']}")


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--base-url", required=True)
    a.add_argument("--model", required=True)
    a.add_argument("--engine", required=True, help="label only: vllm | sglang")
    a.add_argument("--label", default="base", help="config label, e.g. bf16, fp8, awq, prefix-on")
    a.add_argument("--workload", default="chat")
    a.add_argument("--mode", choices=["open", "closed"], default="open")
    a.add_argument("--levels", required=True, help="open: req/s list; closed: concurrency list, e.g. 1,2,4")
    a.add_argument("--duration", type=float, default=60, help="open loop: seconds of arrivals per level")
    a.add_argument("--num-requests", type=int, default=200, help="closed loop: requests per level")
    a.add_argument("--warmup", type=int, default=16)
    a.add_argument("--seed", type=int, default=0)
    a.add_argument("--prefix-tokens", type=int, default=0)
    a.add_argument("--prefix-groups", type=int, default=1)
    a.add_argument("--slo-ttft", type=float, default=1.0, help="seconds")
    a.add_argument("--slo-tpot", type=float, default=0.05, help="seconds per output token")
    a.add_argument("--timeout", type=float, default=600)
    a.add_argument("--cooldown", type=float, default=5)
    a.add_argument("--extra-body", default="{}", help="JSON merged into every request body")
    a.add_argument("--reset-cache-path", default="", help="POST here before each level, e.g. /flush_cache")
    a.add_argument("--note", default="", help="free text: engine flags, image digest, anything not auto-captured")
    a.add_argument("--out", required=True)
    args = a.parse_args()

    try:
        import uvloop  # optional: lowers client-side overhead
        uvloop.install()
    except ImportError:
        pass

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "metrics_start.txt").write_text(scrape_metrics(args.base_url))
    levels, summaries = [float(x) for x in args.levels.split(",")], []
    for lv in levels:
        cfg = RunConfig(
            base_url=args.base_url, model=args.model, workload=args.workload, mode=args.mode,
            rate=lv, concurrency=int(lv), duration=args.duration, num_requests=args.num_requests,
            warmup=args.warmup, seed=args.seed, prefix_tokens=args.prefix_tokens,
            prefix_groups=args.prefix_groups, timeout=args.timeout, slo_ttft=args.slo_ttft,
            slo_tpot=args.slo_tpot, extra_body=json.loads(args.extra_body),
            reset_cache_path=args.reset_cache_path)
        print(f"[{args.engine}/{args.label}] {args.mode} level={lv:g}")
        results = run(cfg)
        s = summarise(results, args.slo_ttft, args.slo_tpot)
        s["level"] = lv
        summaries.append(s)
        print("  " + _fmt(s))
        tag = f"{args.label}_{args.mode}_{lv:g}"
        with open(out / f"{tag}.jsonl", "w") as f:
            for r in results:
                d = dataclasses.asdict(r)
                d["itl"] = [round(x, 5) for x in d["itl"]]
                f.write(json.dumps(d) + "\n")
        (out / f"metrics_after_{tag}.txt").write_text(scrape_metrics(args.base_url))
        time.sleep(args.cooldown)
    (out / "summary.json").write_text(json.dumps({
        "engine": args.engine, "label": args.label, "note": args.note,
        "config": {k: v for k, v in vars(args).items()}, "env": collect_env(args.base_url),
        "levels": summaries}, indent=2))
    print(f"wrote {out}/summary.json")


if __name__ == "__main__":
    main()
