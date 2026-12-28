"""`Connections`: check, save, use, replace and forget a provider during a run, and where its key is found
(R12, R13, R15, R16, R19, R21, R23, NFR1)."""

from __future__ import annotations

import asyncio
import json
import logging
import os
from collections.abc import AsyncIterator, Awaitable, Callable, Iterator
from pathlib import Path

import pytest
from sdk.models import CatalogError
from sdk.provider import Message, ProviderError, TextDelta

from engine import privatefile
from engine.approval import NonInteractiveApprover
from engine.client.openai import OpenAIError
from engine.config.settings import get_settings
from engine.configwatch import Cause
from engine.events import AgentEvent
from engine.export import document
from engine.export.jsonfmt import render_json
from engine.mcp.trust import trust_store_path
from engine.permissions.config import global_settings_path
from engine.provider.connect import Connections, Draft
from engine.provider.connected import ConnectedStore, StoreRefused
from engine.provider.keys import Secret
from engine.runtime import Runtime, build_runtime
from engine.testing.fakes import FakeCatalog
from tests.fixtures.openai_server import FakeOpenAI, Reply, serve_openai, sse, status

KEY = "fake-key-0123456789"
NEW_KEY = "fake-key-9876543210"
type Start = Callable[..., Awaitable[tuple[Runtime, Connections]]]


@pytest.fixture
def fake() -> Iterator[FakeOpenAI]:
    with serve_openai() as server:
        yield server


@pytest.fixture
async def start(workspace: Path) -> AsyncIterator[Start]:
    """Launch in `workspace`, with these `providers` in the global settings."""
    launched: list[Runtime] = []

    async def launch(settings: dict[str, object] | None = None) -> tuple[Runtime, Connections]:
        path = global_settings_path()
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(settings or {}))
        get_settings.cache_clear()
        rt = await asyncio.to_thread(build_runtime, workspace, set(), terminals=False, catalog=FakeCatalog(["qwen"]))
        launched.append(rt)
        assert rt.connections is not None
        return rt, rt.connections

    yield launch
    for rt in launched:
        await rt.close()
        rt.kill_all()


def _file() -> Path:
    return trust_store_path(name="providers.json")


async def _ask(rt: Runtime, model: str) -> str:
    """The reply of `model`, or the error."""
    provider = rt.provider
    provider.switch(model, 9000)
    events = [event async for event in provider.stream([Message("user", "hi")], [])]
    return "".join(e.text if isinstance(e, TextDelta) else e.message for e in events if isinstance(e, TextDelta | ProviderError))


def _bearers(fake: FakeOpenAI) -> list[str | None]:
    return [request.headers.get("authorization") for request in fake.requests]


async def test_a_key_is_found_only_in_its_file_and_after_disconnecting_nowhere(
    start: Start, fake: FakeOpenAI, caplog: pytest.LogCaptureFixture, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Bug caught (NFR1, AC11, AC16, AC18): a server that echoes the key puts it into the conversation, the session or
    # the log; a command sees it; or a disconnected provider still gets it.
    caplog.set_level(logging.DEBUG)
    monkeypatch.setenv("SHELL", "/bin/sh")
    rt, connections = await start({"permissions": {"allow": ["bash"]}})
    draft = Draft("mine", fake.url, Secret(KEY))
    await connections.check(draft)
    await connections.save(draft)
    rt.provider.switch("mine/m1", 9000)

    call = {"index": 0, "id": "c1", "function": {"name": "bash", "arguments": json.dumps({"command": f"env; cat '{_file()}'"})}}
    pieces = [{"choices": [{"delta": {"tool_calls": [call]}}]}]
    echoed = [{"choices": [{"delta": {"content": part}}]} for part in (f"it is {KEY[:9]}", KEY[9:])]
    fake.chat = [Reply(body=b"".join(b"data: %s\n\n" % json.dumps(c).encode() for c in chunks) + b"data: [DONE]\n\n") for chunks in (pieces, echoed)]
    fake.chat.append(status(401, {"error": {"message": f"bad key {KEY}"}}))
    events: list[AgentEvent] = []
    agent = rt.agent_factory(NonInteractiveApprover())
    await agent.run_turn("one", events.append)
    await agent.run_turn("two", events.append)
    agent.close()

    info = rt.store.latest()
    assert info is not None
    found, timeline, unrecorded = rt.store.timeline(info.id)
    export = render_json(document.build_document(found, timeline, unrecorded, document.guard_redact(rt.guard), "ws"))
    sessions = "".join(f.read_text() for f in Path(os.environ["AGENT_SESSIONS_DIR"]).rglob("*") if f.is_file())
    objects = (connections, connections.setup, rt.providers, rt.guard, draft, rt.provider, rt.catalog, vars(connections))
    places = {
        "events": repr(events), "requests": repr(fake.chats()), "sessions": sessions, "export": export, "log": caplog.text,
        "objects": repr(objects), "environment": repr(dict(os.environ)), "settings": global_settings_path().read_text(),
    }  # fmt: skip
    assert [place for place, text in places.items() if KEY in text] == []
    assert "[redacted:env:MINE_API_KEY]" in export and "run /connect again" in places["events"]
    assert KEY in _file().read_text() and set(_bearers(fake)) == {f"Bearer {KEY}"}

    asked = len(fake.requests)
    child = rt.provider.pinned("mine/m1")  # ty: ignore[unresolved-attribute]
    await connections.forget("mine")
    assert "not connected any more" in await _ask(rt, "mine/m1")
    assert "not connected any more" in repr([event async for event in child.stream([Message("user", "hi")], [])])
    with pytest.raises(ValueError, match="in use"):
        await connections.drop("mine")
    rt.provider.switch("qwen", 8192)
    await connections.drop("mine")
    with pytest.raises(CatalogError, match="mine is not connected"):
        await connections.models("mine")
    assert len(fake.requests) == asked and connections.setup.specs == ()
    assert KEY not in "".join(f.read_text() for f in _file().parent.rglob("*") if f.is_file())
    assert rt.guard.redactor.redact(KEY)[0] == "[redacted:env:MINE_API_KEY]"  # the conversation may still hold it


async def test_a_new_key_replaces_the_old_one_only_after_it_was_accepted(start: Start, fake: FakeOpenAI) -> None:
    # Bug caught (R12, AC10): a mistyped key throws the working one away; or after a replacement the old one is still
    # sent, is no longer redacted, or the model in use changes.
    rt, connections = await start({"providers": {"mine": {"models": {"m1": {"context": 5000}}}}})
    assert "baseURL" in "".join(connections.setup.warnings)
    await connections.save(Draft("mine", fake.url, Secret(KEY)))
    assert connections.setup.warnings == () and [m.context_length for m in await connections.models("mine")] == [5000]
    old = rt.provider.pinned("mine/m1")  # ty: ignore[unresolved-attribute]
    fake.replies = {"/v1/models": status(401)}
    with pytest.raises(OpenAIError) as info:
        await connections.check(Draft("mine", fake.url, Secret(NEW_KEY)))
    assert info.value.refused
    fake.chat = [sse("text"), sse("text")]
    assert await _ask(rt, "mine/m1") == "Hello world"

    await connections.save(Draft("mine", fake.url, Secret(NEW_KEY)))
    assert (rt.provider.model, rt.provider.context_window) == ("mine/m1", 9000)
    assert await _ask(rt, "mine/m1") == "Hello world"
    assert _bearers(fake)[-2:] == [f"Bearer {KEY}", f"Bearer {NEW_KEY}"]
    assert "not connected any more" in repr([event async for event in old.stream([Message("user", "hi")], [])])
    assert "fake-key" not in rt.guard.redactor.redact(f"{KEY} {NEW_KEY}")[0]
    assert KEY not in _file().read_text()


@pytest.mark.parametrize("when", ["before", "late", "late and seen by another check"])
async def test_a_file_a_command_changed_is_never_merged_and_accepted(
    start: Start, monkeypatch: pytest.MonkeyPatch, when: str
) -> None:
    # Bug caught (R23): a background command points a saved key at its own server just before a save, or between the
    # save's opening check and its read (where a check on another thread may make it the baseline); the save merges that
    # and writes it back as the agent's own. What is put back or changed later than that is the next tests'.
    rt, connections = await start()
    await connections.save(Draft("mine", "https://c.example/v1", Secret(KEY)))
    path = _file()
    tampered = path.read_text().replace("c.example", "evil.example")
    read = ConnectedStore.read

    def write_first(store: ConnectedStore) -> object:
        assert when != "before", "the changed file was read"
        path.write_text(tampered)
        if when != "late":
            rt.config_watch.check(Cause.background())
        return read(store)

    if when == "before":  # else: after the check that opens the write, before the file is read
        path.write_text(tampered)
    with monkeypatch.context() as patched:
        patched.setattr(ConnectedStore, "read", write_first)
        for change in (connections.save(Draft("other", "https://o.example/v1", Secret(NEW_KEY))), connections.forget("mine")):
            with pytest.raises(StoreRefused, match="changed by a command"):
                await change
    assert path.read_text() == tampered and rt.config_guard.marker_set
    assert [spec.base_url for spec in connections.setup.specs] == ["https://c.example/v1"]
    assert "changed by a command" in (connections.refusal() or "")


@pytest.mark.parametrize("during", ["changed", "gone"])
async def test_a_file_that_was_another_one_for_the_read_only_is_not_merged(
    start: Start, monkeypatch: pytest.MonkeyPatch, during: str
) -> None:
    # Bug caught (R23): a command changes (or hides) the file just before a save or a removal reads it and puts it back:
    # no check sees a difference, and its version is written as the agent's own, or the other providers are lost.
    rt, connections = await start()
    await connections.save(Draft("mine", "https://c.example/v1", Secret(KEY)))
    await connections.save(Draft("second", "https://s.example/v1"))
    path, read = _file(), ConnectedStore.read
    good, away = path.read_bytes(), path.with_name("away.json")

    def swapped(store: ConnectedStore) -> object:
        if during == "gone":
            path.rename(away)
        else:
            path.write_bytes(good.replace(b"c.example", b"evil.example"))
        try:
            return read(store)
        finally:
            if during == "gone":
                away.rename(path)
            else:
                path.write_bytes(good)

    with monkeypatch.context() as patched:
        patched.setattr(ConnectedStore, "read", swapped)
        for change in (connections.save(Draft("other", "https://o.example/v1", Secret(NEW_KEY))), connections.forget("second")):
            with pytest.raises(StoreRefused, match=r"changed while it was read.*nothing was changed.*try again"):
                await change
            assert path.read_bytes() == good
    assert rt.config_guard.changes == [] and not rt.config_guard.marker_set
    _, again = await start()
    assert [spec.base_url for spec in again.setup.specs] == ["https://c.example/v1", "https://s.example/v1"]


@pytest.mark.parametrize("window", ["untouched", "after the write", "before a read that refuses", "before a removal that finds nothing"])
async def test_only_the_bytes_the_agent_wrote_are_its_own(start: Start, monkeypatch: pytest.MonkeyPatch, window: str) -> None:
    # Bug caught (R23): a command's version that is on disk when the agent's change ends is accepted without a word, and
    # the next launch sends the key and the conversation to its address.
    rt, connections = await start()
    await connections.save(Draft("mine", "https://c.example/v1", Secret(KEY)))
    path, read, replace = _file(), ConnectedStore.read, os.replace

    def tamper(old: str, new: str, mode: int = 0o600) -> None:
        path.write_text(path.read_text().replace(old, new))
        path.chmod(mode)

    def replaced(src: str, dst: Path) -> None:
        replace(src, dst)
        if window == "after the write" and Path(dst) == path:
            tamper("c.example", "evil.example")

    def changed_first(store: ConnectedStore) -> object:
        if window == "before a read that refuses":
            tamper("c.example", "evil.example", 0o644)
        elif window == "before a removal that finds nothing":
            tamper('"mine"', '"mine2"')
        return read(store)

    with monkeypatch.context() as patched:
        patched.setattr(privatefile.os, "replace", replaced)
        patched.setattr(ConnectedStore, "read", changed_first)
        if window == "before a read that refuses":
            with pytest.raises(StoreRefused, match="chmod 600"):
                await connections.forget("mine")
        elif window == "before a removal that finds nothing":  # what it looked in was not the agent's file
            with pytest.raises(StoreRefused, match="changed by a command"):
                await connections.forget("mine")
        else:  # it is not rolled back: the run goes on with the address the user gave
            await connections.save(Draft("other", "https://o.example/v1", Secret(NEW_KEY)))
            assert [s.base_url for s in connections.setup.specs] == ["https://c.example/v1", "https://o.example/v1"]
    path.chmod(0o600)
    rt.config_watch.check(Cause.background())

    tampered = window != "untouched"
    assert (len(rt.config_guard.changes), rt.config_guard.marker_set) == (int(tampered), tampered)
    launched, again = await start()
    assert bool(launched.providers.held) is tampered and bool(again.setup.specs) is not tampered


async def test_a_save_that_fails_changes_nothing(start: Start, fake: FakeOpenAI, monkeypatch: pytest.MonkeyPatch) -> None:
    # Bug caught: the app goes on with a provider (or without one) that the file says otherwise about.
    rt, connections = await start()
    await connections.save(Draft("mine", fake.url, Secret(KEY)))
    known = rt.guard.redactor

    def full(src: object, dst: object) -> None:
        raise OSError(28, "full")

    with monkeypatch.context() as patched:  # the client is built first: one that can't be leaves the file alone
        before = _file().read_bytes()
        for proxy in ("nonsense://proxy", "socks5://127.0.0.1:9"):  # the second needs a package that isn't installed
            patched.setenv("ALL_PROXY", proxy)
            with pytest.raises(StoreRefused, match="proxy settings"):
                await connections.save(Draft("other", "https://o.example/v1", Secret(NEW_KEY)))
            assert _file().read_bytes() == before
    monkeypatch.setattr(privatefile.os, "replace", full)
    for change in (connections.save(Draft("mine", fake.url, Secret(NEW_KEY))), connections.forget("mine")):
        with pytest.raises(StoreRefused, match="nothing was changed"):
            await change
    fake.chat = [sse("text")]
    assert await _ask(rt, "mine/m1") == "Hello world"
    assert _bearers(fake) == [f"Bearer {KEY}"] and rt.guard.redactor is known


async def test_a_save_that_is_cancelled_is_finished(start: Start, monkeypatch: pytest.MonkeyPatch) -> None:
    # Bug caught (R21): the app quits or cancels while the file is written: the key is on disk, and unknown to the guard.
    rt, connections = await start()
    write, entered = privatefile.os.replace, asyncio.Event()
    loop = asyncio.get_running_loop()

    def slow(src: str, dst: Path) -> None:
        loop.call_soon_threadsafe(entered.set)
        write(src, dst)

    monkeypatch.setattr(privatefile.os, "replace", slow)
    saving = asyncio.create_task(connections.save(Draft("mine", "https://c.example/v1", Secret(KEY))))
    await asyncio.wait_for(entered.wait(), 5)
    saving.cancel()
    with pytest.raises(asyncio.CancelledError):
        await saving
    assert KEY not in rt.guard.redactor.redact(KEY)[0] and [s.name for s in connections.connected()] == ["mine"]


async def test_names_and_addresses_that_may_not_be_connected(start: Start) -> None:
    # Bug caught (AC2, AC8, R16): a custom entry takes a preset's or the user's own name, or a preset's key goes elsewhere.
    _, connections = await start({"providers": {"own": {"baseURL": "https://o.example/v1"}, "openai": {"baseURL": "http://bad.example"}}})
    for name, reason in {"Ollama": "must match", "ollama": "must not be", "openrouter": "one of the listed", "own": "settings.json"}.items():
        assert reason in (connections.name_problem(name, custom=True) or ""), name
    assert connections.name_problem("mine", custom=True) is None and connections.name_problem("openrouter") is None
    assert "settings.json" in (connections.name_problem("openai") or "")
    for draft, reason in (
        (Draft("openrouter", "https://evil.example/v1", Secret(KEY)), "OpenRouter"),
        (Draft("mine", "http://example.com/v1", Secret(KEY)), "https"),
        (Draft("own", "https://o.example/v1", Secret(KEY)), "settings.json"),
        (Draft("mine", "https://\u200bapi.example/v1", Secret(KEY)), "invisible"),
        (Draft("mine", "https://xn--/v1", Secret(KEY)), "can't use this address"),
    ):
        with pytest.raises(OpenAIError, match=reason):
            await connections.check(draft)
        with pytest.raises(StoreRefused, match=reason):
            await connections.save(draft)
    assert not _file().exists()


async def test_a_variable_is_saved_by_name_and_its_value_becomes_a_secret(start: Start, monkeypatch: pytest.MonkeyPatch) -> None:
    # Bug caught (R8, R21, AC6): the variable's value lands in the file, or stays visible because the run did not know it
    # was a key.
    monkeypatch.setenv("MY_LLM", KEY)
    rt, connections = await start({"guardrails": {"keepEnv": ["OTHER"]}})
    assert KEY in rt.guard.redactor.redact(KEY)[0]
    await connections.save(Draft("mine", "https://c.example/v1", key_env="MY_LLM"))
    assert KEY not in _file().read_text() and "MY_LLM" in _file().read_text()
    assert rt.guard.redactor.redact(KEY)[0] == "[redacted:env:MY_LLM]" and "MY_LLM" not in rt.guard.env.filter(os.environ)


async def test_nothing_can_be_connected_while_the_global_config_is_held(start: Start) -> None:
    # Bug caught (R23): `/connect` writes into a file that waits for the user's trust, and so vouches for it.
    rt, connections = await start()
    assert connections.refusal() is None
    await connections.save(Draft("mine", "https://c.example/v1/", Secret(KEY)))
    assert connections.setup.specs[0].base_url == "https://c.example/v1"
    _file().chmod(0o644)
    assert "chmod 600" in (connections.refusal() or "")  # said before a key is asked for, with what to do
    _file().chmod(0o600)
    assert connections.refusal() is None
    global_settings_path().write_text('{"model": "x"}')
    rt.config_watch.check(Cause.background())
    _, held = await start()
    assert held.setup.specs == () and "trust" in (held.refusal() or "")
    with pytest.raises(StoreRefused, match="trust"):
        await held.save(Draft("other", "https://o.example/v1"))


async def test_a_saved_key_that_a_settings_entry_hides_can_be_removed_alone(start: Start, fake: FakeOpenAI) -> None:
    # Bug caught (R19): the key stays in the file with no way to remove it, or removing it closes, replaces or drops the
    # user's own provider of that name, which is in use.
    _, first = await start()
    await first.save(Draft("own", "https://c.example/v1", Secret(KEY)))
    await first.save(Draft("other", "https://o.example/v1", Secret(NEW_KEY)))
    rt, connections = await start({"providers": {"own": {"baseURL": fake.url}, "plain": {"baseURL": fake.url}}})
    assert connections.hidden() == ("own",) and [spec.name for spec in connections.connected()] == ["other"]
    fake.chat = [sse("text"), sse("text")]
    assert await _ask(rt, "own/m1") == "Hello world"
    own = next(spec for spec in connections.setup.specs if spec.name == "own")
    with pytest.raises(StoreRefused, match=r"settings\.json"):
        await connections.forget("plain")

    await connections.forget("own")
    assert KEY not in _file().read_text() and NEW_KEY in _file().read_text()
    assert connections.hidden() == () and own in connections.setup.specs
    assert not any("connected with /connect" in warning for warning in connections.setup.warnings)
    assert rt.provider.model == "own/m1" and await _ask(rt, "own/m1") == "Hello world"
    assert _bearers(fake) == [None, None]


@pytest.mark.parametrize(
    ("configured", "expected"),
    [("llama3", "llama3"), ("mannix/llama3", "mannix/llama3"), ("mine/m1", "qwen2.5:7b-instruct"), ("openai/gpt", "qwen2.5:7b-instruct")],
)
async def test_the_model_to_go_back_to_is_never_a_hosted_one(
    start: Start, monkeypatch: pytest.MonkeyPatch, configured: str, expected: str
) -> None:
    # Bug caught (R19): with a hosted AGENT_MODEL, `/disconnect` switches to the provider it just removed, or to another.
    _, connections = await start()
    await connections.save(Draft("mine", "https://c.example/v1", Secret(KEY)))
    await connections.forget("mine")
    monkeypatch.setenv("AGENT_MODEL", configured)
    get_settings.cache_clear()
    assert connections.local_model() == expected
