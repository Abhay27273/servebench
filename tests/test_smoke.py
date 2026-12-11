"""End-to-end against the mock: the harness must show queueing under overload."""
from bench.metrics import summarise
from bench.runner import RunConfig, run


def _go(url, **kw):
    cfg = RunConfig(base_url=url, model="mock", workload="smoke", warmup=4, seed=0, **kw)
    return summarise(run(cfg), cfg.slo_ttft, cfg.slo_tpot)


def test_open_loop_low_vs_overload(mock_url):
    low = _go(mock_url, mode="open", rate=5, duration=2)
    over = _go(mock_url, mode="open", rate=100, duration=2)   # mock capacity ~ 4 slots / ~85 ms = ~47 req/s
    assert low["error_rate"] == 0 and over["error_rate"] == 0
    assert low["length_mismatch"] == 0 and over["length_mismatch"] == 0
    assert low["ttft_ms"]["p99"] < 150
    assert over["ttft_ms"]["p99"] > 5 * low["ttft_ms"]["p99"]  # queueing visible
    assert low["sched_lag_ms_p99"] < 50                        # load generator keeps up


def test_closed_loop_concurrency(mock_url):
    s = _go(mock_url, mode="closed", concurrency=2, num_requests=30)
    s8 = _go(mock_url, mode="closed", concurrency=8, num_requests=30)
    assert s["n_ok"] == s8["n_ok"] == 30
    assert s8["req_per_s"] > s["req_per_s"]                    # more concurrency -> more throughput (until slots fill)
