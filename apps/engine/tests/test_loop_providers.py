"""A turn on a provider model through the real launch, loop and session recorder, against the fake server
(AC1, AC2, AC5, NFR2)."""

from __future__ import annotations

import asyncio
import json
import logging
import os
from pathlib import Path

import pytest
from src.approval import NonInteractiveApprover
from src.config.settings import get_settings
from src.events import AgentEvent, AssistantText, Notice, ToolFinished
from src.permissions.config import global_settings_path
from src.runtime import build_runtime
from src.testing.fakes import FakeCatalog

from tests.fixtures.openai_server import FakeOpenAI, serve_openai, sse, status

KEY = "sk-loop-test-9876543210"


def _turn(workspace: Path, fake: FakeOpenAI, prompt: str) -> tuple[list[AgentEvent], list[dict]]:
    """One turn on `fake/m1`; the events and the session file's records."""
    path = global_settings_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"providers": {"fake": {"baseURL": fake.url, "apiKeyEnv": "FAKE_KEY"}}}))
    get_settings.cache_clear()
    rt = build_runtime(workspace, set(), terminals=False, model="fake/m1", catalog=FakeCatalog([]), plugins_found=[])
    events: list[AgentEvent] = []

    async def run() -> None:
        agent = rt.agent_factory(NonInteractiveApprover())
        try:
            await agent.run_turn(prompt, events.append)
        finally:
            agent.close()
            await rt.close()

    try:
        asyncio.run(run())
    finally:
        rt.kill_all()
    files = list(Path(os.environ["AGENT_SESSIONS_DIR"]).rglob("*.jsonl"))
    records = [json.loads(line) for f in files for line in f.read_text().splitlines()]
    return events, records


def test_ac1_ac2_text_and_a_split_tool_call_round_trip_with_usage(workspace: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # Bug caught: the split arguments are not assembled, the follow-up request loses the call id, or the usage
    # record names the wire id (`m1`) instead of the full name.
    monkeypatch.setenv("FAKE_KEY", KEY)
    (workspace / "a.txt").write_text("hello from a\n")
    with serve_openai(chat=[sse("tool_split"), sse("text")]) as fake:
        events, records = _turn(workspace, fake, "read a.txt")

    assert "".join(e.delta for e in events if isinstance(e, AssistantText)) == "Let me look.Hello world"
    finished = [e for e in events if isinstance(e, ToolFinished)]
    assert len(finished) == 1 and "hello from a" in finished[0].result.output and not finished[0].result.is_error
    follow_up = fake.chats()[1]["messages"]
    assistant = next(m for m in follow_up if m["role"] == "assistant")
    tool = next(m for m in follow_up if m["role"] == "tool")
    assert assistant["tool_calls"][0]["id"] == "call_abc"
    assert json.loads(assistant["tool_calls"][0]["function"]["arguments"]) == {"path": "a.txt"}
    assert tool["tool_call_id"] == "call_abc" and "hello from a" in tool["content"]
    assert all(body["model"] == "m1" for body in fake.chats())
    usage = [r for r in records if r.get("type") == "usage"]
    assert [(u["model"], u["input_tokens"], u["output_tokens"]) for u in usage] == [("fake/m1", 120, 30), ("fake/m1", 12, 2)]


def test_ac5_an_unset_key_is_named(workspace: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # Bug caught: the request goes out keyless, or the user is not told which variable to set.
    monkeypatch.delenv("FAKE_KEY", raising=False)
    with serve_openai() as fake:
        events, _ = _turn(workspace, fake, "hi")

    errors = [e.text for e in events if isinstance(e, Notice) and e.level == "error"]
    assert any("fake: environment variable FAKE_KEY is not set" in text for text in errors)
    assert fake.chats() == []


def test_ac5_nfr2_a_refused_key_never_reaches_notices_session_or_logs(
    workspace: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    # Bug caught: the server's echo of the key reaches a notice or the session file, or a library logs the header.
    caplog.set_level(logging.DEBUG)
    monkeypatch.setenv("FAKE_KEY", KEY)
    body = {"error": {"message": f"Incorrect API key provided: {KEY}"}}
    with serve_openai(chat=[status(401, body)]) as fake:
        events, records = _turn(workspace, fake, "hi")

    errors = [e.text for e in events if isinstance(e, Notice) and e.level == "error"]
    assert any("fake: the API key was refused (check FAKE_KEY)" in text for text in errors)
    assert KEY not in repr(events) and KEY not in json.dumps(records) and KEY not in caplog.text
