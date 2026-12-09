"""A queue that goes away (Redis restarting, a dropped connection) never stops a worker: it waits and asks
again, and runs queued meanwhile complete once the queue is back. `engine.alive()` says whether workers still
take work - for a health check that restarts a process whose workers stopped."""

import asyncio
import time

from llamphouse.runtime import Engine
from llamphouse.runtime._extras import CONNECTION
from llamphouse.runtime.run_queue import MemoryQueue
from llamphouse.runtime.run_queue.base import LANES, JobQueue
from llamphouse.sdk import Agent


class Away(JobQueue):
    """Jobs in memory, but the first `failures` asks fail as a dropped Redis connection does."""

    def __init__(self, failures: int) -> None:
        self.inner = MemoryQueue()
        self.failures = failures
        self.asked = 0

    async def put(self, job: str) -> None:
        await self.inner.put(job)

    async def get(self, timeout: float | None = None, lanes: tuple[str, ...] = LANES) -> str | None:
        self.asked += 1
        if self.failures > 0:
            self.failures -= 1
            raise ConnectionError("Connection closed by server.")
        return await self.inner.get(timeout or 0.05, lanes=lanes)

    def done(self, job: str) -> None:
        self.inner.done(job)


class Echo(Agent):
    async def run(self, ctx) -> None:
        await ctx.send(f"heard {ctx.input.text}")


async def completes(engine: Engine, text: str, wait: float = 10.0) -> None:
    thread = await engine.thread("echo")
    ref = await engine.start("echo", text, thread=thread)
    end = time.monotonic() + wait
    while time.monotonic() < end:
        if str(engine.run(ref).status) == "completed":
            return
        await asyncio.sleep(0.02)
    raise AssertionError(f"never completed: {engine.run(ref).status}")


async def test_a_worker_waits_out_a_queue_that_is_away_and_carries_on():
    queue = Away(failures=2)
    engine = Engine({"echo": Echo}, workers=1, queue=queue)
    await engine.open()
    try:
        # Two failed asks (1s, then 2s apart): the worker is still there, and takes the run after.
        await completes(engine, "hello")
        assert queue.asked > 2
        assert not any(w.done() for w in engine._workers)
        assert engine.alive()
    finally:
        await engine.close()


async def test_alive_says_when_workers_stopped_or_stopped_asking():
    engine = Engine({"echo": Echo}, workers=1, queue=Away(failures=0))
    await engine.open()
    try:
        await completes(engine, "first")
        assert engine.alive()
        # No ask for longer than allowed: not alive.
        engine._polled = time.monotonic() - 300
        assert not engine.alive(within=120)
        # A worker that ended: not alive, however recently it asked.
        engine._polled = time.monotonic()
        engine._workers[0].cancel()
        await asyncio.gather(engine._workers[0], return_exceptions=True)
        assert not engine.alive()
    finally:
        await engine.close()


async def test_an_in_memory_engine_is_alive_while_it_waits():
    engine = Engine({"echo": Echo}, workers=1, queue=MemoryQueue())
    await engine.open()
    try:
        assert engine.alive()
    finally:
        await engine.close()


async def test_listening_for_config_changes_starts_again_after_the_bus_is_away():
    engine = Engine({"echo": Echo}, workers=1, queue=MemoryQueue())
    calls = 0
    real = engine.bus.listen

    def flaky(*channels):
        nonlocal calls
        calls += 1
        if calls == 1:
            raise ConnectionError("Connection closed by server.")
        return real(*channels)

    engine.bus.listen = flaky
    await engine.open()
    try:
        for _ in range(200):
            if calls >= 2:
                break
            await asyncio.sleep(0.02)
        assert calls >= 2  # it listened again
        news = engine._workers[engine.n_workers + engine.revision_workers]
        assert not news.done()
    finally:
        await engine.close()


def test_redis_connections_notice_they_are_dead():
    assert CONNECTION["health_check_interval"] > 0
    assert CONNECTION["socket_keepalive"] is True
