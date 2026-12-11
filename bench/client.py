"""Streaming client for OpenAI-compatible /v1/completions (vLLM and SGLang both serve it)."""
from __future__ import annotations

import json
import time
from dataclasses import dataclass, field

import aiohttp


@dataclass
class Result:
    idx: int
    scheduled: float | None      # planned send time (s since run start); None in closed loop
    sent: float                  # actual send time (s since run start)
    target_out: int = 0
    ok: bool = False
    error: str = ""
    ttft: float | None = None    # s
    e2e: float | None = None     # s
    itl: list[float] = field(default_factory=list)  # gaps between streamed chunks, s
    prompt_tokens: int = 0
    completion_tokens: int = 0
    length_mismatch: bool = False  # engine returned != requested tokens (ignore_eos not honoured?)


async def send(session, url, model, req, t_start, scheduled, extra_body) -> Result:
    payload = {
        "model": model, "prompt": req.prompt_ids, "max_tokens": req.max_tokens,
        "temperature": 0.0, "stream": True, "stream_options": {"include_usage": True},
        "ignore_eos": True, **extra_body,
    }
    t_send = time.perf_counter()
    res = Result(req.idx, scheduled, t_send - t_start, target_out=req.max_tokens)
    last, events = None, 0
    try:
        async with session.post(url, json=payload) as resp:
            if resp.status != 200:
                res.error = f"HTTP {resp.status}: {(await resp.text())[:160]}"
                res.e2e = time.perf_counter() - t_send
                return res
            async for raw in resp.content:
                line = raw.strip()
                if not line.startswith(b"data:"):
                    continue
                data = line[5:].strip()
                if data == b"[DONE]":
                    break
                now = time.perf_counter()
                chunk = json.loads(data)
                usage = chunk.get("usage")
                if usage:
                    res.prompt_tokens = usage.get("prompt_tokens", 0)
                    res.completion_tokens = usage.get("completion_tokens", 0)
                choices = chunk.get("choices") or []
                if not choices:
                    continue
                c = choices[0]
                if c.get("text") == "" and c.get("finish_reason") is not None:
                    continue  # trailing finish marker, not a token
                events += 1
                if last is None:
                    res.ttft = now - t_send
                else:
                    res.itl.append(now - last)
                last = now
        res.e2e = time.perf_counter() - t_send
        if not res.completion_tokens:
            res.completion_tokens = events  # server gave no usage block
        res.ok = res.ttft is not None
        res.length_mismatch = res.ok and res.completion_tokens != res.target_out
    except Exception as e:  # noqa: BLE001 - record every failure mode, never crash the run
        res.error = repr(e)[:160]
        res.e2e = time.perf_counter() - t_send
    return res
