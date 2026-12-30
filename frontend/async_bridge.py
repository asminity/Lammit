"""Run asynchronous backend calls on a shared event loop for Streamlit."""
import atexit
import asyncio
import queue
import sys
import threading

import streamlit as st

from backend.memory import close_memory
from backend.storage import close_storage


@st.cache_resource
def background_loop():
    loop = asyncio.SelectorEventLoop() if sys.platform == "win32" else asyncio.new_event_loop()
    worker = threading.Thread(target=loop.run_forever, daemon=True)
    worker.start()

    @atexit.register
    def close_loop():
        async def close_services():
            try:
                await close_memory()
            finally:
                await close_storage()

        try:
            asyncio.run_coroutine_threadsafe(close_services(), loop).result()
        finally:
            loop.call_soon_threadsafe(loop.stop)
            worker.join()
            loop.close()

    return loop


_loop = background_loop()


def run_async(coro):
    """Run an async function synchronously."""
    return asyncio.run_coroutine_threadsafe(coro, _loop).result()


def stream_async(async_gen):
    """Convert an async generator into a sync generator for st.write_stream."""
    q = queue.Queue()
    _DONE = object()

    async def _runner():
        try:
            async for item in async_gen:
                q.put(item)
        except Exception as exc:
            q.put(exc)
        finally:
            q.put(_DONE)

    future = asyncio.run_coroutine_threadsafe(_runner(), _loop)
    try:
        while (item := q.get()) is not _DONE:
            if isinstance(item, Exception):
                raise item
            yield item
    finally:
        future.cancel()
