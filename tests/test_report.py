"""report.py: cache-hit parsing, knee detection and an end-to-end run against the mock server."""
import json

from bench import report
from bench.cli import main as cli_main

VLLM_B = "vllm:prefix_cache_queries_total{model_name=\"m\"} 100\nvllm:prefix_cache_hits_total{model_name=\"m\"} 10\n"
VLLM_A = "vllm:prefix_cache_queries_total{model_name=\"m\"} 300\nvllm:prefix_cache_hits_total{model_name=\"m\"} 110\n"


def test_cache_signal_counters_use_delta():
    assert report.cache_signal(VLLM_B, VLLM_A)["cache_hit_ratio"] == 0.5  # (110-10)/(300-100)


def test_cache_signal_gauge_fallback_and_none():
    assert report.cache_signal("", "sglang:cache_hit_rate{x=\"y\"} 0.8\n")["cache_hit_ratio"] == 0.8
    assert report.cache_signal("", "nothing_relevant 1\n") == {}


def test_knee_and_warnings():
    base = dict(series="e/l", mode="open", error_rate=0, length_mismatch=0, sched_lag_p99_ms=1.0)
    rows = [dict(base, level=1, goodput_frac=1.0), dict(base, level=2, goodput_frac=0.95),
            dict(base, level=4, goodput_frac=0.4, sched_lag_p99_ms=50.0, length_mismatch=3)]
    assert report.knee(rows) == {"e/l": 2}
    w = report.warnings(rows)
    assert any("lagged" in x for x in w) and any("token count" in x for x in w)


def test_end_to_end(mock_url, tmp_path, monkeypatch):
    d = tmp_path / "mock_a"
    monkeypatch.setattr("sys.argv", ["cli", "--base-url", mock_url, "--model", "mock", "--engine", "mock", "--label", "a",
                                     "--workload", "smoke", "--mode", "open", "--levels", "5,10", "--duration", "1",
                                     "--warmup", "2", "--cooldown", "0", "--out", str(d)])
    cli_main()
    rows = report.load([str(d)])
    assert [r["level"] for r in rows] == [5.0, 10.0]
    out = tmp_path / "rep"
    out.mkdir()
    assert len(report.plots(rows, out)) == 4 and all(p.exists() for p in out.glob("*.png"))
    assert "mock/a" in report.markdown(rows)
    json.dumps(rows)
