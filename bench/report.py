"""Aggregate one or more result dirs (each holding summary.json) into a table, CSV and plots.

  python -m bench.report results/vllm_bf16 results/sglang_bf16 --out report/

Each result dir = one (engine, label) sweep. Series in the plots are "<engine>/<label>".
"""
from __future__ import annotations

import argparse
import csv
import json
import re
from pathlib import Path

KNEE_GOODPUT_FRAC = 0.90  # a level is "sustainable" if >= 90% of its requests met the SLO

# Counter/gauge names differ between engines and versions. These patterns are matched loosely;
# check the raw metrics_*.txt files for the version you pinned.
_HIT = re.compile(r"^(\S*prefix_cache_hits?\S*?)(\{[^}]*\})?\s+([0-9.eE+-]+)\s*$")
_QRY = re.compile(r"^(\S*prefix_cache_quer\S*?)(\{[^}]*\})?\s+([0-9.eE+-]+)\s*$")
_RATE = re.compile(r"^(\S*cache_hit_rate\S*?)(\{[^}]*\})?\s+([0-9.eE+-]+)\s*$")


def _sum_metric(text: str, rx: re.Pattern) -> float | None:
    vals = [float(m.group(3)) for line in text.splitlines() if (m := rx.match(line.strip()))]
    return sum(vals) if vals else None


def cache_signal(before: str, after: str) -> dict:
    """Prefix-cache evidence from two /metrics snapshots. Returns {} if the engine exposes nothing we recognise."""
    hit_b, hit_a = _sum_metric(before, _HIT), _sum_metric(after, _HIT)
    q_b, q_a = _sum_metric(before, _QRY), _sum_metric(after, _QRY)
    if None not in (hit_b, hit_a, q_b, q_a) and q_a > q_b:
        return {"cache_hit_ratio": (hit_a - hit_b) / (q_a - q_b), "source": "hit/query counters (delta)"}
    rate = _sum_metric(after, _RATE)
    if rate is not None:
        return {"cache_hit_ratio": rate, "source": "hit-rate gauge (instantaneous, not a delta)"}
    return {}


def load(dirs: list[str]) -> list[dict]:
    rows = []
    for d in map(Path, dirs):
        s = json.loads((d / "summary.json").read_text())
        mode = s["config"]["mode"]
        prev = (d / "metrics_start.txt").read_text() if (d / "metrics_start.txt").exists() else ""
        for lv in s["levels"]:
            tag = f"{s['label']}_{mode}_{lv['level']:g}"
            mf = d / f"metrics_after_{tag}.txt"
            after = mf.read_text() if mf.exists() else ""
            sig = cache_signal(prev, after) if after else {}
            prev = after or prev
            rows.append({
                "series": f"{s['engine']}/{s['label']}", "engine": s["engine"], "label": s["label"], "mode": mode,
                "level": lv["level"], "n_ok": lv["n_ok"], "n_requests": lv["n_requests"],
                "error_rate": lv["error_rate"], "req_per_s": lv["req_per_s"],
                "output_tok_per_s": lv["output_tok_per_s"], "goodput_req_per_s": lv["goodput_req_per_s"],
                "goodput_frac": lv["goodput_frac"],
                "ttft_p50_ms": lv["ttft_ms"]["p50"], "ttft_p99_ms": lv["ttft_ms"]["p99"],
                "tpot_p50_ms": lv["tpot_ms"]["p50"], "tpot_p99_ms": lv["tpot_ms"]["p99"],
                "itl_p99_ms": lv["itl_ms"]["p99"], "sched_lag_p99_ms": lv["sched_lag_ms_p99"],
                "length_mismatch": lv["length_mismatch"],
                "cache_hit_ratio": sig.get("cache_hit_ratio"),
                "cache_hit_source": sig.get("source", ""),
            })
    return rows


def knee(rows: list[dict]) -> dict[str, float | None]:
    """Per series: highest level where goodput_frac >= KNEE_GOODPUT_FRAC and error rate is 0 (max SLO-compliant load)."""
    out: dict[str, float | None] = {}
    for s in sorted({r["series"] for r in rows}):
        ok = [r["level"] for r in rows if r["series"] == s and r["goodput_frac"] >= KNEE_GOODPUT_FRAC and r["error_rate"] == 0]
        out[s] = max(ok) if ok else None
    return out


def warnings(rows: list[dict]) -> list[str]:
    """Reasons a row must not be used in a comparison. Printed at the top of the report on purpose."""
    w = []
    for r in rows:
        where = f"{r['series']} @ {r['level']:g}"
        if r["length_mismatch"]:
            w.append(f"{where}: {r['length_mismatch']} requests returned a different token count (ignore_eos not honoured?)")
        if r["mode"] == "open" and r["sched_lag_p99_ms"] is not None and r["sched_lag_p99_ms"] > 10:
            w.append(f"{where}: load generator lagged p99 {r['sched_lag_p99_ms']:.0f} ms, so this is not true open loop")
        if r["error_rate"] > 0:
            w.append(f"{where}: {r['error_rate']:.1%} of requests failed")
    return w


def markdown(rows: list[dict]) -> str:
    cols = [("series", "series"), ("level", "level"), ("goodput_req_per_s", "goodput r/s"), ("goodput_frac", "SLO ok"),
            ("output_tok_per_s", "out tok/s"), ("ttft_p50_ms", "TTFT p50"), ("ttft_p99_ms", "TTFT p99"),
            ("tpot_p99_ms", "TPOT p99"), ("itl_p99_ms", "ITL p99"), ("error_rate", "err"), ("cache_hit_ratio", "cache hit")]

    def f(k, v):
        if v is None or v == "":
            return "-"
        if k in ("goodput_frac", "error_rate", "cache_hit_ratio"):
            return f"{v:.0%}"
        return f"{v:g}" if k in ("series", "level") else f"{v:.1f}"

    lines = ["| " + " | ".join(h for _, h in cols) + " |", "|" + "---|" * len(cols)]
    for r in sorted(rows, key=lambda r: (r["series"], r["level"])):
        lines.append("| " + " | ".join(f(k, r[k]) if k != "series" else r[k] for k, _ in cols) + " |")
    return "\n".join(lines)


def plots(rows: list[dict], out: Path) -> list[Path]:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    specs = [("goodput_req_per_s", "Goodput (req/s meeting SLO)"), ("ttft_p99_ms", "TTFT p99 (ms)"),
             ("itl_p99_ms", "Inter-token latency p99 (ms)"), ("output_tok_per_s", "Output throughput (tok/s)")]
    xlabel = "offered rate (req/s)" if rows and rows[0]["mode"] == "open" else "concurrency"
    paths = []
    for key, title in specs:
        fig, ax = plt.subplots(figsize=(6.5, 4))
        for s in sorted({r["series"] for r in rows}):
            pts = sorted((r["level"], r[key]) for r in rows if r["series"] == s and r[key] is not None)
            ax.plot([p[0] for p in pts], [p[1] for p in pts], marker="o", label=s)
        ax.set_xlabel(xlabel)
        ax.set_ylabel(title)
        ax.set_title(title)
        if key.endswith("_ms"):
            ax.set_yscale("log")
        ax.grid(alpha=0.3)
        ax.legend()
        p = out / f"{key}.png"
        fig.tight_layout()
        fig.savefig(p, dpi=130)
        plt.close(fig)
        paths.append(p)
    return paths


def main():
    a = argparse.ArgumentParser()
    a.add_argument("dirs", nargs="+", help="result dirs containing summary.json")
    a.add_argument("--out", default="report")
    args = a.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    rows = load(args.dirs)
    with open(out / "results.csv", "w", newline="") as fh:
        wr = csv.DictWriter(fh, fieldnames=list(rows[0]))
        wr.writeheader()
        wr.writerows(rows)
    parts = []
    w = warnings(rows)
    if w:
        parts += ["## Warnings (do not compare these rows until resolved)", *[f"- {x}" for x in w], ""]
    parts += ["## Results", markdown(rows), "", f"## Max level with >= {KNEE_GOODPUT_FRAC:.0%} of requests inside the SLO and no errors"]
    parts += [f"- {s}: {k if k is not None else 'none (SLO missed at every level tested)'}" for s, k in knee(rows).items()]
    (out / "report.md").write_text("\n".join(parts) + "\n")
    plots(rows, out)
    print("\n".join(parts))
    print(f"\nwrote {out}/report.md, results.csv and PNGs")


if __name__ == "__main__":
    main()
