"""Best-effort environment capture so every result file records what produced it."""
from __future__ import annotations

import json
import platform
import subprocess
import sys
import urllib.request
from datetime import datetime, timezone
from importlib import metadata


def _get(url, timeout=3):
    try:
        with urllib.request.urlopen(url, timeout=timeout) as r:
            txt = r.read().decode()[:20000]
        try:
            return json.loads(txt)
        except ValueError:
            return txt
    except Exception as e:  # noqa: BLE001
        return f"unavailable: {e!r}"


def _gpu():
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=name,driver_version,memory.total,clocks.max.sm", "--format=csv,noheader"],
            capture_output=True, text=True, timeout=5)
        return out.stdout.strip().splitlines() or "nvidia-smi returned nothing"
    except Exception as e:  # noqa: BLE001
        return f"unavailable: {e!r}"


def _pkg(name):
    try:
        return metadata.version(name)
    except metadata.PackageNotFoundError:
        return None


def collect_env(base_url: str) -> dict:
    base = base_url.rstrip("/")
    return {
        "time_utc": datetime.now(timezone.utc).isoformat(),
        "python": sys.version.split()[0], "platform": platform.platform(),
        "gpu_local": _gpu(),
        "harness_pkgs": {p: _pkg(p) for p in ("aiohttp", "numpy")},
        "server_probe": {p: _get(base + p) for p in ("/version", "/get_server_info", "/v1/models")},
    }


def scrape_metrics(base_url: str) -> str:
    out = _get(base_url.rstrip("/") + "/metrics")
    return out if isinstance(out, str) else json.dumps(out)
