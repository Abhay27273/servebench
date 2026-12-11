"""Open-loop (fixed Poisson arrival rate) and closed-loop (fixed concurrency) runners."""
from __future__ import annotations

import asyncio
import time
from dataclasses import dataclass, field

import aiohttp
import numpy as np

from .client import Result, send
from .workloads import make_workload


@dataclass
class RunConfig:
    base_url: str
    model: str
    workload: str = "chat"
    mode: str = "open"            # open | closed
    rate: float = 1.0             # req/s, open loop
    duration: float = 60.0        # s of arrivals, open loop
    concurrency: int = 8          # closed loop
    num_requests: int = 200       # closed loop
    warmup: int = 16
    seed: int = 0
    prefix_tokens: int = 0
    prefix_groups: int = 1
    timeout: float = 600.0
    slo_ttft: float = 1.0         # s
    slo_tpot: float = 0.05        # s/token
    extra_body: dict = field(default_factory=dict)
    reset_cache_path: str = ""    # e.g. /flush_cache (SGLang) or /reset_prefix_cache (vLLM)


def poisson_arrivals(rate, duration, seed):
    rng = np.random.default_rng([seed, 3])
    t = np.cumsum(rng.exponential(1.0 / rate, size=int(rate * duration * 1.5) + 100))
    return t[t < duration]


async def _closed(s, url, cfg, reqs, concurrency):
    t0, it, out = time.perf_counter(), iter(reqs), []

    async def worker():
        for r in it:  # shared iterator: safe, no await between next() calls
            out.append(await send(s, url, cfg.model, r, t0, None, cfg.extra_body))

    await asyncio.gather(*(worker() for _ in range(max(1, concurrency))))
    return out


async def _open(s, url, cfg, reqs, arrivals):
    t0 = time.perf_counter()

    async def fire(req, at):
        delay = at - (time.perf_counter() - t0)
        if delay > 0:
            await asyncio.sleep(delay)
        return await send(s, url, cfg.model, req, t0, float(at), cfg.extra_body)

    return list(await asyncio.gather(*(fire(r, a) for r, a in zip(reqs, arrivals))))


async def _run(cfg: RunConfig) -> list[Result]:
    url = cfg.base_url.rstrip("/") + "/v1/completions"
    # limit=0: no client-side connection cap, otherwise "open loop" silently becomes closed loop.
    conn = aiohttp.TCPConnector(limit=0)
    async with aiohttp.ClientSession(connector=conn, timeout=aiohttp.ClientTimeout(total=cfg.timeout)) as s:
        if cfg.reset_cache_path:
            try:
                async with s.post(cfg.base_url.rstrip("/") + cfg.reset_cache_path) as r:
                    print(f"  cache reset -> HTTP {r.status}")
            except Exception as e:  # noqa: BLE001
                print(f"  WARNING: cache reset failed: {e!r}")
        n_warm = max(cfg.warmup, 2 * cfg.prefix_groups) if cfg.warmup else 0
        if n_warm:
            warm = make_workload(n_warm, cfg.workload, cfg.seed + 1000, prefix_seed=cfg.seed,
                                 prefix_tokens=cfg.prefix_tokens, prefix_groups=cfg.prefix_groups)
            wres = await _closed(s, url, cfg, warm, min(4, n_warm))
            if not any(r.ok for r in wres):
                raise RuntimeError(f"all warmup requests failed, first error: {wres[0].error}")
        if cfg.mode == "open":
            arrivals = poisson_arrivals(cfg.rate, cfg.duration, cfg.seed)
            reqs = make_workload(len(arrivals), cfg.workload, cfg.seed,
                                 prefix_tokens=cfg.prefix_tokens, prefix_groups=cfg.prefix_groups)
            return await _open(s, url, cfg, reqs, arrivals)
        reqs = make_workload(cfg.num_requests, cfg.workload, cfg.seed,
                             prefix_tokens=cfg.prefix_tokens, prefix_groups=cfg.prefix_groups)
        return await _closed(s, url, cfg, reqs, cfg.concurrency)


def run(cfg: RunConfig) -> list[Result]:
    return asyncio.run(_run(cfg))
