"""Synthetic, seeded workloads. Lengths are lognormal; prompts are random token IDs.

Shapes below are SYNTHETIC presets, not measurements of any real traffic.
Prompts are sent as token-ID lists so input length is exact and tokenizer-independent.
Caveat: random-token prompts give gibberish output, which is fine for latency/throughput
but NOT representative for speculative decoding (acceptance rates will be unrealistic).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

PRESETS = {
    "chat":         dict(in_median=300,  in_sigma=0.8, in_max=4096, out_median=250,  out_sigma=0.7, out_max=1024),
    "rag":          dict(in_median=3000, in_sigma=0.4, in_max=8192, out_median=200,  out_sigma=0.5, out_max=512),
    "decode_heavy": dict(in_median=128,  in_sigma=0.5, in_max=1024, out_median=1000, out_sigma=0.4, out_max=2048),
    "smoke":        dict(in_median=32,   in_sigma=0.1, in_max=64,   out_median=16,   out_sigma=0.01, out_max=20),
}


@dataclass
class Request:
    idx: int
    prompt_ids: list[int]
    max_tokens: int
    prefix_group: int  # -1 when no shared prefix


def _lognormal(rng, median, sigma, lo, hi, n):
    x = rng.lognormal(mean=np.log(median), sigma=sigma, size=n)
    return np.clip(np.rint(x), lo, hi).astype(int)


def make_workload(n, preset, seed, *, prefix_seed=None, prefix_tokens=0, prefix_groups=1,
                  id_range=(1000, 30000), in_min=16, out_min=8):
    """n requests. Shared prefixes depend only on (prefix_seed or seed), never on n,
    so a warmup workload can reuse the exact prefixes of the measured workload."""
    p = PRESETS[preset]
    rng = np.random.default_rng([seed, 2])
    prng = np.random.default_rng([seed if prefix_seed is None else prefix_seed, 1])
    lo, hi = id_range
    in_len = _lognormal(rng, p["in_median"], p["in_sigma"], in_min, p["in_max"], n)
    out_len = _lognormal(rng, p["out_median"], p["out_sigma"], out_min, p["out_max"], n)
    prefixes = [prng.integers(lo, hi, size=prefix_tokens).tolist() for _ in range(prefix_groups)] if prefix_tokens else []
    reqs = []
    for i in range(n):
        g = int(rng.integers(prefix_groups)) if prefix_tokens else -1
        pre = prefixes[g] if prefix_tokens else []
        uniq = max(in_min, int(in_len[i]) - prefix_tokens)  # total = prefix + unique tail
        reqs.append(Request(i, pre + rng.integers(lo, hi, size=uniq).tolist(), int(out_len[i]), g))
    return reqs
