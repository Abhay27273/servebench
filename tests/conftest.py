import asyncio
import threading

import pytest
from aiohttp import web

from bench.mock_server import make_app


@pytest.fixture(scope="module")
def mock_url():
    loop, started, info = asyncio.new_event_loop(), threading.Event(), {}

    async def start():
        runner = web.AppRunner(make_app(slots=4, decode_ms=5, prefill_ms_per_1k=10))
        await runner.setup()
        site = web.TCPSite(runner, "127.0.0.1", 0)
        await site.start()
        info["port"] = site._server.sockets[0].getsockname()[1]
        started.set()

    def main():
        asyncio.set_event_loop(loop)
        loop.run_until_complete(start())
        loop.run_forever()

    threading.Thread(target=main, daemon=True).start()
    assert started.wait(10)
    yield f"http://127.0.0.1:{info['port']}"
    loop.call_soon_threadsafe(loop.stop)
