"""An asyncio loop on its own thread and helpers to read a web sink's queue."""


class _LoopThread:
    """A running asyncio loop on its own thread, standing in for uvicorn's."""

    def __init__(self):
        import asyncio
        import threading

        self.loop = asyncio.new_event_loop()
        self.thread = threading.Thread(target=self.loop.run_forever, daemon=True)
        self.thread.start()

    def run(self, coro):
        import asyncio

        return asyncio.run_coroutine_threadsafe(coro, self.loop).result(5)

    def close(self):
        self.loop.call_soon_threadsafe(self.loop.stop)
        self.thread.join(5)
        self.loop.close()


async def _subscribe(sink):
    return sink.subscribe()


async def _drain(q):
    out = []
    while not q.empty():
        out.append(q.get_nowait())
    return out
