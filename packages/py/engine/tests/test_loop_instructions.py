"""`instructions` URLs through the agent: fetched at a turn's start, once, behind project trust (spec R12-R16, AC9-AC11)."""

from __future__ import annotations

import json
from datetime import date
from pathlib import Path

import httpx
import pytest
from sdk.provider import Done, ProviderEvent, TextDelta
from sdk.tools.base import ToolContext

from engine.configwatch import Cause
from engine.events import AgentEvent, Notice, TurnEnded
from engine.instruction_settings import InstructionSources
from engine.loop import Agent
from engine.mcp.trust import TrustStore, trust_store_path
from engine.permissions.config import global_settings_path, project_settings_path
from engine.runtime import build_runtime
from engine.testing.fakes import FakeCatalog, Gate, MemoryRecorder, RecordingApprover, ScriptedProvider

URL = "https://x.test/rules.md"
Script = list[list[ProviderEvent | Gate]]


def _said() -> Script:
    return [[TextDelta("ok"), Done(1, 1)] for _ in range(3)]


def _transport(calls: list[str], how: str = "ok") -> httpx.MockTransport:
    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(str(request.url))
        if how == "timeout":
            raise httpx.ReadTimeout("slow", request=request)
        return httpx.Response(500 if how == "500" else 200, content="be kind", headers={"content-type": "text/plain"})

    return httpx.MockTransport(handler)


def _system(provider: ScriptedProvider, request: int = 0) -> str:
    return str(provider.requests[request][0][0].content)


@pytest.mark.parametrize(
    ("how", "warning"),
    [("ok", None), ("500", "(HTTP 500)"), ("timeout", "(timed out)")],
)
async def test_a_global_url_is_fetched_by_the_first_turn_once_and_a_failure_never_stops_a_turn(
    tmp_path: Path, how: str, warning: str | None
) -> None:
    # Bug caught: a fetch per turn, a failure retried (a warning each turn) or ending the turn, the text not in the prompt.
    settings = global_settings_path()
    settings.parent.mkdir(parents=True, exist_ok=True)
    settings.write_text(json.dumps({"instructions": [URL]}))
    ws = tmp_path / "ws"
    ws.mkdir()
    calls: list[str] = []
    provider = ScriptedProvider(_said(), context_window=100_000)
    agent = Agent(
        provider, [], RecordingApprover([]), ToolContext(ws, 5.0), 10, recorder=MemoryRecorder(), today=lambda: date(2026, 1, 2),
        instruction_sources=InstructionSources(global_settings=settings, project_settings=project_settings_path(ws), transport=_transport(calls, how)),
    )
    events: list[AgentEvent] = []
    for _ in range(2):
        await agent.run_turn("go", events.append)
    notes = [e.text for e in events if isinstance(e, Notice) and e.text.startswith("instructions ")]
    assert len(calls) == 1
    assert sum(isinstance(e, TurnEnded) for e in events) == 2
    if warning is None:
        assert notes == [] and "be kind" in _system(provider) and f"## {URL}" in _system(provider)
    else:
        assert len(notes) == 1 and notes[0].endswith(f"could not be fetched {warning}") and "be kind" not in _system(provider)


@pytest.mark.parametrize("how", ["stored", "accepted", "declined", "revoked"])
async def test_a_project_url_is_fetched_only_with_project_trust_and_right_after_accepting(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, how: str
) -> None:
    # Bug caught: a repository's URL fetched before the user trusted its settings; a yes that needs a restart; a no
    # that still fetches; a prompt that is not held open for a file with only an `instructions` key.
    ws = tmp_path / "ws"
    settings = project_settings_path(ws)
    settings.parent.mkdir(parents=True)
    settings.write_text(json.dumps({"instructions": [URL]}))
    if how in ("stored", "revoked"):
        TrustStore(trust_store_path(name="permission-trust.json")).trust(ws.resolve(), settings.read_bytes())
    monkeypatch.chdir(ws)
    calls: list[str] = []
    provider = ScriptedProvider(_said())
    rt = build_runtime(ws, set(), terminals=False, provider=provider, catalog=FakeCatalog(["x"]), instruction_transport=_transport(calls))
    agent = rt.agent_factory(RecordingApprover([]))
    rules = rt.permissions.rules
    try:
        trusted = how in ("stored", "revoked")
        assert rt.instruction_sources is not None and rules.pending_trust is not trusted
        assert rt.instruction_sources.project_urls() == ([] if trusted else [URL])  # what the prompt lists
        await agent.run_turn("one", lambda e: None)
        assert len(calls) == trusted  # nothing fetched while the project is untrusted
        if how == "accepted":
            rules.trust_project()  # the user said yes mid-session: no restart
        if how == "revoked":  # a command rewrote the project settings: the config watch revokes its trust
            settings.write_text(json.dumps({"instructions": [URL, "https://y.test/more.md"]}))
            rt.config_watch.check(Cause.background())
        await agent.run_turn("two", lambda e: None)
    finally:
        await rt.close()
    fetched = how in ("stored", "accepted")
    assert len(calls) == (fetched or how == "revoked") and ("be kind" in _system(provider, 1)) is fetched


async def test_a_new_session_fetches_the_urls_again(tmp_path: Path) -> None:
    # Bug caught: `/new` keeping the first session's fetched text, so an edited page is never picked up without a restart.
    from engine.approval import Approver
    from engine.host.session import SessionHost
    from engine.provider.windows import Windows
    from engine.session import FileRecorder, SessionStore, sessions_root, workspace_dir
    from engine.testing.fakes import FakeCatalog
    from engine.tools import default_tools

    settings = global_settings_path()
    settings.parent.mkdir(parents=True, exist_ok=True)
    settings.write_text(json.dumps({"instructions": [URL]}))
    root = (tmp_path / "ws").resolve()
    root.mkdir()
    calls: list[str] = []
    sources = InstructionSources(global_settings=settings, project_settings=project_settings_path(root), transport=_transport(calls))
    provider = ScriptedProvider([])
    sessions = sessions_root(None)

    def factory(approver: Approver) -> Agent:
        recorder = FileRecorder(workspace_dir(sessions, root), root)
        return Agent(provider, default_tools(), approver, ToolContext(root, 5.0), 5, recorder=recorder, instruction_sources=sources)

    host = SessionHost(
        factory, provider, root, windows=Windows(8192, True), store=SessionStore(sessions, root),
        recorder_factory=lambda: FileRecorder(workspace_dir(sessions, root), root), catalog=FakeCatalog(["fake"]),
    )
    await sources.fetch_pending(lambda m: None, str)
    await host.new_session()
    await sources.fetch_pending(lambda m: None, str)
    assert len(calls) == 2


async def test_a_url_added_to_a_trusted_projects_settings_between_turns_is_not_fetched(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Bug caught: the fetch re-reading the project file before the config watch (run at a turn's end) revokes its trust,
    # so a URL from a `git pull` is fetched and sits in the prompt for a turn.
    ws = tmp_path / "ws"
    settings = project_settings_path(ws)
    settings.parent.mkdir(parents=True)
    settings.write_text(json.dumps({"instructions": []}))
    TrustStore(trust_store_path(name="permission-trust.json")).trust(ws.resolve(), settings.read_bytes())
    monkeypatch.chdir(ws)
    calls: list[str] = []
    provider = ScriptedProvider(_said())
    rt = build_runtime(ws, set(), terminals=False, provider=provider, catalog=FakeCatalog(["x"]), instruction_transport=_transport(calls))
    agent = rt.agent_factory(RecordingApprover([]))
    try:
        await agent.run_turn("one", lambda e: None)
        settings.write_text(json.dumps({"instructions": [URL]}))
        await agent.run_turn("two", lambda e: None)
    finally:
        await rt.close()
    assert calls == [] and "be kind" not in _system(provider, 1)
