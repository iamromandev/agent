"""The ACP methods outside a turn: the handshake, opening sessions, two at once, and errors."""

from __future__ import annotations

import asyncio
import threading
import time
from pathlib import Path

import pytest
from acp import RequestError
from sdk.testing.helpers import wait_until

from engine.acp import session as session_module
from engine.config import get_settings
from engine.session import SessionStore, sessions_root
from engine.testing.acp import call, reply
from engine.testing.fakes import Gate

GITHUB = "ghp_1234567890abcdefghijklmnopqrstuvwxyzABCD"


async def test_initialize_answers_version_1_and_only_what_works(acp_client) -> None:
    # Bug caught: the client's version is echoed, or a phase 2 capability is offered before it works.
    h = acp_client()
    for version in (1, 2, 99):
        got = await h.request("initialize", protocolVersion=version, clientCapabilities={})
        assert got["protocolVersion"] == 1
        assert got["agentInfo"] == {"name": "agent", "title": "Agent", "version": "1.2.3"}
        assert got["authMethods"] == []
        assert got["agentCapabilities"] == {"sessionCapabilities": {"close": {}}}


async def test_a_folder_that_cannot_be_used_is_refused_and_nothing_starts(acp_client, tmp_path: Path) -> None:
    # Bug caught: a relative path opens the agent's own start folder, or a missing one is created.
    h = acp_client()
    (tmp_path / "file").write_text("x")
    for params in (
        {"cwd": "relative"},
        {"cwd": str(tmp_path / "missing")},
        {"cwd": str(tmp_path / "file")},
        {"cwd": str(tmp_path), "additionalDirectories": [str(tmp_path)]},
    ):
        with pytest.raises(RequestError) as refused:
            await h.request("session/new", mcpServers=[], **params)
        assert refused.value.code == -32602
    assert h.providers == {} and not (tmp_path / "missing").exists()


async def test_two_sessions_run_at_once_and_an_always_in_one_still_asks_in_the_other(acp_client, tmp_path: Path) -> None:
    # Bug caught: one session's open approval blocks the other's requests, or they share grants.
    h = acp_client()
    await h.start()
    gate = Gate()
    h.answers = ["always", gate]
    first = await h.open(tmp_path / "a", [call("1", "bash", command="echo a"), call("2", "bash", command="echo a"), reply("one")])
    second = await h.open(tmp_path / "b", [call("1", "bash", command="echo a"), reply("two")])
    third = await h.open(tmp_path / "a2", [reply("three")])
    assert await h.prompt(first) == "end_turn"
    assert len(h.asks) == 1  # the second `echo a` in the same chat was covered by the "always"
    waiting = asyncio.create_task(h.prompt(second))
    await gate.reached.wait()
    began = time.monotonic()
    assert await h.prompt(third) == "end_turn"
    assert time.monotonic() - began < 1
    assert h.text(third) == "three" and not waiting.done()
    gate.release.set()
    assert await waiting == "end_turn"


async def test_a_session_is_saved_under_its_id_as_the_terminal_app_reads_it(acp_client, tmp_path: Path) -> None:
    # Bug caught: the id the editor gets is not the saved session's, so `agent --resume <id>` finds nothing.
    h = acp_client()
    session_id = await h.open(tmp_path / "ws", [reply("hello")])
    await h.prompt(session_id, "hi there")
    await h.request("session/close", sessionId=session_id)
    loaded = SessionStore(sessions_root(get_settings().sessions_dir), tmp_path / "ws").load(session_id)
    assert [(m.role, m.content) for m in loaded.history] == [("user", "hi there"), ("assistant", "hello")]


async def test_servers_from_the_editor_are_not_started_and_said_once(acp_client, tmp_path: Path) -> None:
    # Bug caught: a passed MCP server is started (or dropped silently) before phase 2 supports it.
    h = acp_client()
    await h.start()
    server = {"name": "files", "command": "/bin/echo", "args": [], "env": []}
    session_id = await h.open(tmp_path / "ws", [reply("ok")], mcpServers=[server])
    await h.prompt(session_id)
    assert h.connector.connects == []
    assert len([u for u in h.updates("notice") if "files" in f"{u}"]) == 1
    response = next(i for i, m in enumerate(h.messages) if (m.get("result") or {}).get("sessionId") == session_id)
    notice = next(i for i, m in enumerate(h.messages) if m.get("method") == "session/update")
    assert response < notice  # the client knows the id before it hears anything about it


async def test_errors_are_protocol_errors_that_quote_neither_a_secret_nor_the_request(
    acp_client, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Bug caught: the library's own handling sends `str(exc)` or echoes the parameters it could not read.
    h = acp_client()
    for method, params, code in (
        ("session/prompt", {"sessionId": "nope", "prompt": []}, -32602),
        ("session/list", {}, -32601),
        ("session/prompt", {"sessionId": {"token": GITHUB}, "prompt": 3}, -32602),
    ):
        with pytest.raises(RequestError) as refused:
            await h.request(method, **params)
        assert refused.value.code == code
        assert GITHUB not in f"{refused.value.data}"

    def broken(*args: object, **kwargs: object) -> None:
        raise RuntimeError(f"cannot open {GITHUB}")

    monkeypatch.setattr(session_module, "launch_notices", broken)
    with pytest.raises(RequestError) as failed:
        await h.open(tmp_path / "ws")
    assert failed.value.code == -32603
    assert "cannot open [redacted:github-token]" in f"{failed.value.data}"
    monkeypatch.undo()
    await wait_until(lambda: not h.agent.live)  # the half-open session was closed


async def test_a_session_that_opens_while_the_agent_closes_is_closed_too(
    acp_client, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Bug caught: `close` misses a session whose runtime is still being built, so its processes and lock stay.
    h = acp_client()
    building, go = threading.Event(), threading.Event()
    build = h.agent._factory

    def slow(cwd: Path) -> object:
        building.set()
        go.wait(10)
        return build(cwd)

    monkeypatch.setattr(h.agent, "_factory", slow)
    opening = asyncio.create_task(h.open(tmp_path / "ws"))
    await wait_until(building.is_set)
    await h.agent.close()
    go.set()
    with pytest.raises(RequestError) as refused:
        await opening
    assert "closing" in f"{refused.value.data}"
    assert not h.agent.live
    assert list(sessions_root(get_settings().sessions_dir).rglob("*.lock")) == []
