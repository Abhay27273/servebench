"""Fake OpenAI-compatible server to TEST THE HARNESS ONLY. Never report numbers from this.

`slots` models limited batch capacity: when all slots are busy, new requests queue, so TTFT
blows up once the offered rate exceeds capacity (what a real engine does under overload)."""
from __future__ import annotations

import argparse
import asyncio
import json

from aiohttp import web


def make_app(slots=8, decode_ms=10.0, prefill_ms_per_1k=20.0):
    sem = asyncio.Semaphore(slots)

    async def completions(request):
        body = await request.json()
        prompt = body["prompt"]
        n_prompt = len(prompt) if isinstance(prompt, list) else len(str(prompt).split())
        n_out = int(body.get("max_tokens", 16))
        async with sem:
            await asyncio.sleep(n_prompt * prefill_ms_per_1k / 1000 / 1000)
            resp = web.StreamResponse(headers={"Content-Type": "text/event-stream"})
            await resp.prepare(request)
            for _ in range(n_out):
                await asyncio.sleep(decode_ms / 1000)
                chunk = {"choices": [{"index": 0, "text": "x", "finish_reason": None}]}
                await resp.write(f"data: {json.dumps(chunk)}\n\n".encode())
            end = {"choices": [{"index": 0, "text": "", "finish_reason": "length"}]}
            usage = {"choices": [], "usage": {"prompt_tokens": n_prompt, "completion_tokens": n_out}}
            await resp.write(f"data: {json.dumps(end)}\n\ndata: {json.dumps(usage)}\n\ndata: [DONE]\n\n".encode())
            return resp

    async def version(request):
        return web.json_response({"version": "mock"})

    app = web.Application()
    app.router.add_post("/v1/completions", completions)
    app.router.add_get("/version", version)
    return app


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--port", type=int, default=8000)
    p.add_argument("--slots", type=int, default=8)
    p.add_argument("--decode-ms", type=float, default=10.0)
    p.add_argument("--prefill-ms-per-1k", type=float, default=20.0)
    a = p.parse_args()
    web.run_app(make_app(a.slots, a.decode_ms, a.prefill_ms_per_1k), port=a.port)
