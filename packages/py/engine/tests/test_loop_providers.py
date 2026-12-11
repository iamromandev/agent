"""A turn on a provider model through the real launch, loop and session recorder, against the fake server
(AC1, AC2, AC5, NFR2)."""

from __future__ import annotations

import asyncio
import json
import logging
import os
from pathlib import Path

import pytest

from engine.approval import NonInteractiveApprover
from engine.config.settings import get_settings
from engine.events import AgentEvent, Notice
from engine.permissions.config import global_settings_path
from engine.runtime import build_runtime
from engine.testing.fakes import FakeCatalog
from tests.fixtures.openai_server import FakeOpenAI, serve_openai, status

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
