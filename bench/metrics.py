"""Summary statistics. Latencies in ms. Wall clock = first send -> last completion (includes drain)."""
from __future__ import annotations

from collections import Counter

import numpy as np


def _dist(a):
    a = np.asarray(a, dtype=float) * 1000.0
    if a.size == 0:
        return {k: float("nan") for k in ("mean", "p50", "p90", "p95", "p99")}
    return {"mean": float(a.mean()), **{f"p{q}": float(np.percentile(a, q)) for q in (50, 90, 95, 99)}}


def _tpot(r):
    return (r.e2e - r.ttft) / (r.completion_tokens - 1) if r.completion_tokens > 1 else 0.0


def summarise(results, slo_ttft: float, slo_tpot: float) -> dict:
    ok = [r for r in results if r.ok]
    n = len(results)
    if n == 0:
        return {}
    wall = max(max(r.sent + (r.e2e or 0.0) for r in results) - min(r.sent for r in results), 1e-9)
    good = sum(1 for r in ok if r.ttft <= slo_ttft and _tpot(r) <= slo_tpot)
    itl = np.concatenate([np.asarray(r.itl) for r in ok]) if ok else np.array([])
    lags = [r.sent - r.scheduled for r in results if r.scheduled is not None]
    return {
        "n_requests": n, "n_ok": len(ok), "error_rate": 1 - len(ok) / n,
        "wall_s": wall,
        "req_per_s": len(ok) / wall,
        "output_tok_per_s": sum(r.completion_tokens for r in ok) / wall,
        "input_tok_per_s": sum(r.prompt_tokens for r in ok) / wall,
        "goodput_req_per_s": good / wall,
        "goodput_frac": good / n,
        "slo": {"ttft_s": slo_ttft, "tpot_s": slo_tpot},
        "ttft_ms": _dist([r.ttft for r in ok]),
        "tpot_ms": _dist([_tpot(r) for r in ok if r.completion_tokens > 1]),
        "itl_ms": _dist(itl),
        "e2e_ms": _dist([r.e2e for r in ok]),
        "sched_lag_ms_p99": float(np.percentile(lags, 99) * 1000) if lags else None,
        "length_mismatch": sum(r.length_mismatch for r in ok),
        "errors": dict(Counter(r.error[:80] for r in results if r.error).most_common(5)),
    }
