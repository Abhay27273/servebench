import math

from bench.client import Result
from bench.metrics import summarise


def _r(i, sent, ttft, e2e, n_tok, ok=True, sched=None):
    return Result(idx=i, scheduled=sched, sent=sent, target_out=n_tok, ok=ok, ttft=ttft, e2e=e2e,
                  itl=[(e2e - ttft) / (n_tok - 1)] * (n_tok - 1), prompt_tokens=100, completion_tokens=n_tok)


def test_known_values():
    rs = [_r(0, 0.0, 0.1, 1.1, 11), _r(1, 0.5, 0.2, 2.2, 21)]
    s = summarise(rs, slo_ttft=1.0, slo_tpot=0.2)
    assert s["n_ok"] == 2 and s["error_rate"] == 0
    assert math.isclose(s["wall_s"], 2.7)                 # 0.5 + 2.2 - 0.0
    assert math.isclose(s["output_tok_per_s"], 32 / 2.7)
    assert math.isclose(s["tpot_ms"]["p50"], 100.0)       # both requests: 0.1 s/token
    assert s["goodput_frac"] == 1.0


def test_goodput_respects_slo_and_failures():
    rs = [_r(0, 0.0, 0.1, 1.1, 11), _r(1, 0.0, 3.0, 4.0, 11),
          Result(idx=2, scheduled=None, sent=0.0, ok=False, error="HTTP 500", e2e=0.1)]
    s = summarise(rs, slo_ttft=1.0, slo_tpot=0.2)
    assert s["n_ok"] == 2 and s["goodput_frac"] == 1 / 3  # slow TTFT and the failure both excluded
    assert "HTTP 500" in s["errors"]


def test_sched_lag():
    rs = [_r(0, 0.010, 0.1, 1.0, 5, sched=0.0), _r(1, 1.001, 0.1, 1.0, 5, sched=1.0)]
    assert summarise(rs, 1, 1)["sched_lag_ms_p99"] > 9
