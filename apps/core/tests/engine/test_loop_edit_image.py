"""edit_image inside the loop: pasted-image labels, approval rules and plan mode (AC4, AC5)."""

from __future__ import annotations

import hashlib
import json
from datetime import date
from pathlib import Path
from typing import Any

import pytest
from core.engine.approval import Choice, Decision
from core.engine.checkpoints.store import CheckpointStore
from core.engine.guardrails.setup import Guardrails
from core.engine.imagegen import EDIT_COMMAND, EDIT_EXTRA, MfluxGenerator
from core.engine.loop import Agent
from core.engine.mcp.trust import TrustStore
from core.engine.mode import Mode
from core.engine.permissions.setup import Rules, prepare
from core.engine.provider.base import Done, Image, ProviderEvent, TextDelta, ToolCall, ToolCallEvent
from core.engine.tools import default_tools
from core.engine.tools.base import ToolContext
from core.engine.tools.image import EditImageTool
from core.testing.fakes import Gate, MemoryRecorder, RecordingApprover, ScriptedProvider
from core.testing.image_fakes import fake_mflux, png

ONCE = Decision(Choice.ONCE)
PASTE = Image("png", png(40, 30) + b"pasted", "clipboard")
CALL: dict[str, Any] = {"prompt": "sketch it", "image": "clipboard:1", "path": "sketch.png", "width": 256, "height": 256, "seed": 1}


@pytest.fixture
def workspace(tmp_path: Path) -> Path:
    root = tmp_path / "ws"
    root.mkdir()
    return root.resolve()


@pytest.fixture
def ctx(workspace: Path) -> ToolContext:
    return ToolContext(workspace=workspace, bash_timeout=5.0)


@pytest.fixture(autouse=True)
def _cache(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("HF_HUB_CACHE", str(tmp_path / "hub"))


def _script(**overrides: Any) -> list[list[ProviderEvent | Gate]]:
    return [[ToolCallEvent(ToolCall("c1", "edit_image", {**CALL, **overrides})), Done(10, 5)], [TextDelta("done"), Done(1, 1)]]


def _agent(
    ctx: ToolContext,
    tmp_path: Path,
    decisions: list[Decision] | None = None,
    *,
    mode: Mode = Mode.BUILD,
    rules: Rules | None = None,
    script: list[list[ProviderEvent | Gate]] | None = None,
    editor: bool = True,
    checkpoints: CheckpointStore | None = None,
) -> tuple[Agent, ScriptedProvider, RecordingApprover]:
    folder = tmp_path / "bin"
    folder.mkdir(exist_ok=True)
    generator = MfluxGenerator(fake_mflux(folder, EDIT_COMMAND), "x/y", 20, Guardrails.off(ctx.workspace), extra=EDIT_EXTRA)
    provider = ScriptedProvider(script or _script(), context_window=100_000)
    approver = RecordingApprover(decisions)
    agent = Agent(
        provider,
        [*default_tools(), *([EditImageTool(generator)] if editor else [])],
        approver,
        ctx,
        25,
        today=lambda: date(2026, 11, 21),
        recorder=MemoryRecorder(),
        rules=rules,
        checkpoints=checkpoints,
    )
    agent.set_mode(mode)
    return agent, provider, approver


async def _run(agent: Agent, *pasted: Image, text: str = "sketch this") -> None:
    await agent.run_turn(text, lambda event: None, pasted=pasted)


def _tool_message(agent: Agent) -> str:
    return next(m.content for m in agent.history if m.role == "tool")


def _rules(workspace: Path, tmp_path: Path, **settings: list[str]) -> Rules:
    path = tmp_path / "global.json"
    path.write_text(json.dumps({"permissions": settings}))
    return prepare(workspace, path, TrustStore(tmp_path / "trust.json"), {}).rules






async def test_a_call_with_clipboard_1_gives_mflux_exactly_the_pasted_bytes(
    ctx: ToolContext, tmp_path: Path, workspace: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    dump = tmp_path / "dump.json"
    monkeypatch.setenv("FAKE_MFLUX_DUMP", str(dump))
    agent, _, approver = _agent(ctx, tmp_path, [ONCE])
    await _run(agent, PASTE)
    seen = json.loads(dump.read_text())
    assert seen["shas"][seen["inputs"][0]] == hashlib.sha256(PASTE.data).hexdigest()
    assert approver.requests[0].preview is not None and "source: clipboard:1 (PNG, 40\u00d730," in approver.requests[0].preview.body
    assert _tool_message(agent).startswith("edited sketch.png (PNG, 256\u00d7256, ")
















