"""assemble_video inside the loop: approval rules, plan mode, Esc, redaction and /undo through the journal."""

from __future__ import annotations

import json
from datetime import date
from pathlib import Path
from typing import Any

import pytest
from engine.approval import Choice, Decision
from engine.loop import Agent
from engine.mcp.trust import TrustStore
from engine.mode import Mode
from engine.permissions.setup import Rules, prepare
from engine.testing.fakes import Gate, MemoryRecorder, RecordingApprover, ScriptedProvider
from engine.tools import default_tools
from sdk.guardrails.setup import Guardrails
from sdk.provider import Done, ProviderEvent, TextDelta, ToolCall, ToolCallEvent
from sdk.testing.image_fakes import png
from sdk.tools.base import ToolContext

# Imported through importorskip, not `from media ...`: the media extra exists only on Apple Silicon, so ty on
# Linux CI could not resolve a static import (the test is skipped there anyway).
tools_media = pytest.importorskip("media.tools.media")
media_testing = pytest.importorskip("media.testing")
fake_ffmpeg = media_testing.fake_ffmpeg
fake_media = media_testing.fake_media
wav_bytes = media_testing.wav_bytes
AssembleVideoTool = tools_media.AssembleVideoTool

ONCE = Decision(Choice.ONCE)
CALL: dict[str, Any] = {
    "scenes": [{"image": "a.png", "audio": "n.wav", "text": "Hello there"}, {"image": "a.png", "duration": 2}],
    "path": "out.mp4",
}


@pytest.fixture
def workspace(tmp_path: Path) -> Path:
    root = tmp_path / "ws"
    root.mkdir()
    (root / "a.png").write_bytes(png(40, 30))
    (root / "n.wav").write_bytes(wav_bytes(2.0))
    return root.resolve()


@pytest.fixture
def ctx(workspace: Path) -> ToolContext:
    return ToolContext(workspace=workspace, bash_timeout=5.0)


@pytest.fixture(autouse=True)
def _fakes(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    folder = tmp_path / "bin"
    folder.mkdir()
    monkeypatch.setattr(tools_media, "MEDIA_HELPER", fake_media(folder))
    fake_ffmpeg(folder)
    (folder / "temp").mkdir()
    monkeypatch.setenv("TMPDIR", str(folder / "temp"))
    monkeypatch.setattr("tempfile.tempdir", None)


def _script() -> list[list[ProviderEvent | Gate]]:
    return [[ToolCallEvent(ToolCall("c1", "assemble_video", CALL)), Done(10, 5)], [TextDelta("done"), Done(1, 1)]]


def _agent(
    ctx: ToolContext,
    tmp_path: Path,
    decisions: list[Decision] | None = None,
    *,
    mode: Mode = Mode.BUILD,
    rules: Rules | None = None,
) -> tuple[Agent, ScriptedProvider, RecordingApprover]:
    provider = ScriptedProvider(_script(), context_window=100_000)
    approver = RecordingApprover(decisions)
    video = AssembleVideoTool(tmp_path / "bin" / "ffmpeg-fake", 20, Guardrails.off(ctx.workspace))
    agent = Agent(
        provider,
        default_tools(extra=[video]),
        approver,
        ctx,
        25,
        today=lambda: date(2026, 11, 22),
        recorder=MemoryRecorder(),
        rules=rules,
    )
    agent.set_mode(mode)
    return agent, provider, approver


def _tool_message(agent: Agent) -> str:
    return next(m.content for m in agent.history if m.role == "tool")


def _rules(workspace: Path, tmp_path: Path, **settings: list[str]) -> Rules:
    path = tmp_path / "global.json"
    path.write_text(json.dumps({"permissions": settings}))
    return prepare(workspace, path, TrustStore(tmp_path / "trust.json"), {}).rules


async def test_accept_edits_mode_still_asks(ctx: ToolContext, workspace: Path, tmp_path: Path) -> None:
    agent, _, approver = _agent(ctx, tmp_path, [Decision(Choice.DENY)], mode=Mode.EDITS)
    await agent.run_turn("make a reel", lambda event: None)
    assert len(approver.requests) == 1 and not (workspace / "out.mp4").exists()
