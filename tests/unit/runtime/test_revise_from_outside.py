"""Revising a session from outside its runs (`engine.revise`): a timer or another service prepares a
revision - a summary made while nobody was talking, say - and asks for it with the version it read. The
same background job as any revision; nothing asked when one is in flight or the session moved on."""

import asyncio
import os

import pytest

from llamphouse.runtime.data_store import MemoryStore, PostgresStore
from llamphouse.runtime.sessions import SessionProvider
from llamphouse.sdk import Agent, Message, Sender
from llamphouse.sdk.testing import Scenario

ANN = Sender.person("ann", "Ann")
POSTGRES = os.environ.get("LLAMPHOUSE_TEST_POSTGRES")


@pytest.fixture(params=["memory", pytest.param("postgres", marks=pytest.mark.skipif(not POSTGRES, reason="no Postgres"))])
async def stores(request):
    """A store, and how another process gets one on the same data."""
    if request.param == "memory":
        store = MemoryStore()
        yield store, store.fresh
    else:
        import asyncpg

        con = await asyncpg.connect(POSTGRES)
        await con.execute("drop schema public cascade; create schema public")
        await con.close()
        yield PostgresStore(POSTGRES), lambda: PostgresStore(POSTGRES)


class Chatty(Agent):
    async def run(self, ctx) -> None:
        await ctx.send(f"heard {ctx.input.text}")


class Given(SessionProvider):
    """Revises with the summary it is given: it, then the last message."""

    def __init__(self, release: asyncio.Event | None = None):
        self.release = release
        self.asked: list[dict] = []

    async def revise(self, session, options):
        self.asked.append(dict(options))
        if self.release is not None:
            await self.release.wait()  # a slow revision
        summary = Message.create(Sender.system("summary"), options["summary"])
        return [summary, *session.messages[-1:]]


async def talked(sc: Scenario, *texts: str):
    thread = await sc.thread("chatty")
    for text in texts:
        await sc.say(thread, text, by=ANN)
        await sc.settle()
    return thread, sc.session(sc.runs(thread)[-1].ref).id


async def test_a_session_is_revised_from_outside_with_what_the_caller_gives():
    provider = Given()
    async with Scenario({"chatty": Chatty}, sessions=provider) as sc:
        _, session_id = await talked(sc, "one", "two")
        info = await sc.session_info(session_id)
        assert [m.text for m in info.messages][-1] == "heard two" and not info.revising

        assert await sc.revise(session_id, {"summary": "we said one and two"}, version=info.version)
        await sc.settle()
        after = await sc.session_info(session_id)
        assert [m.text for m in after.messages] == ["we said one and two", "heard two"]
        assert after.version == info.version + 1 and after.revisions == 1
        assert provider.asked == [{"reason": "requested", "summary": "we said one and two"}]
        log = sc.sessions[session_id].log
        assert [e["kind"] for e in log] == ["session.revision.started", "session.revision.completed"]


async def test_nothing_is_asked_when_the_session_moved_on_since_it_was_read():
    provider = Given()
    async with Scenario({"chatty": Chatty}, sessions=provider) as sc:
        thread, session_id = await talked(sc, "one")
        read = await sc.session_info(session_id)
        await sc.say(thread, "two", by=ANN)  # a run joins the session meanwhile
        await sc.settle()

        assert not await sc.revise(session_id, {"summary": "of one only"}, version=read.version)
        await sc.settle()
        assert not provider.asked and not sc.sessions[session_id].log
        # Without a version, or with the current one, it is asked.
        now = await sc.session_info(session_id)
        assert await sc.revise(session_id, {"summary": "of both"}, version=now.version)


async def test_one_revision_at_a_time():
    release = asyncio.Event()
    provider = Given(release)
    async with Scenario({"chatty": Chatty}, sessions=provider) as sc:
        _, session_id = await talked(sc, "one")
        assert await sc.revise(session_id, {"summary": "first"})
        for _ in range(100):  # the job has it now
            if provider.asked:
                break
            await asyncio.sleep(0.01)
        assert (await sc.session_info(session_id)).revising
        assert not await sc.revise(session_id, {"summary": "second"})
        release.set()
        await sc.settle()
        assert [o["summary"] for o in provider.asked] == ["first"]


async def test_a_session_there_is_not_is_refused():
    async with Scenario({"chatty": Chatty}) as sc:
        with pytest.raises(KeyError):
            await sc.revise("session_nope", {"summary": "x"})
        with pytest.raises(KeyError):
            await sc.session_info("session_nope")


async def test_another_process_asks_and_the_revision_is_kept(stores):
    """The real use: the conversation ran in one process; a service elsewhere asks for the revision."""
    store, fresh = stores
    async with Scenario({"chatty": Chatty}, sessions=Given(), store=store) as sc:
        _, session_id = await talked(sc, "one", "two")
    async with Scenario({"chatty": Chatty}, sessions=Given(), store=fresh()) as sc:  # another process
        read = await sc.session_info(session_id)
        assert await sc.revise(session_id, {"summary": "one and two"}, version=read.version)
        await sc.settle()
    async with Scenario({"chatty": Chatty}, sessions=Given(), store=fresh()) as sc:  # and another reads it
        kept = await sc.session_info(session_id)
        assert [m.text for m in kept.messages] == ["one and two", "heard two"]
        assert kept.version == read.version + 1 and not kept.revising
