"""generate_image inside the loop: plan mode, approval rules, redaction, undo and /diff (AC4, AC7, AC14, AC15)."""

from __future__ import annotations

from datetime import date
from pathlib import Path
from typing import Any

import pytest
from engine.approval import Choice, Decision
from engine.checkpoints.store import CheckpointStore
from engine.events import AgentEvent
from engine.loop import Agent
from engine.mcp.trust import TrustStore
from engine.mode import Mode
from engine.permissions.setup import Rules, prepare
from engine.testing.fakes import Gate, MemoryRecorder, RecordingApprover, ScriptedProvider
from engine.tools import default_tools
from sdk.guardrails.setup import Guardrails
from sdk.provider import Done, ProviderEvent, TextDelta, ToolCall, ToolCallEvent
from sdk.tools.base import ToolContext

# Imported through importorskip, not `from image ...`: the image extra exists only on Apple Silicon, so ty on
# Linux CI could not resolve a static import (the test is skipped there anyway).
image_gen = pytest.importorskip("image.clients.mflux")
image_tools = pytest.importorskip("image.tools.images")
image_testing = pytest.importorskip("image.testing")
MfluxGenerator = image_gen.MfluxGenerator
GenerateImageTool = image_tools.GenerateImageTool
fake_mflux = image_testing.fake_mflux

ONCE = Decision(Choice.ONCE)
CALL: dict[str, Any] = {"prompt": "a plane", "path": "icon.png", "width": 256, "height": 256, "seed": 1}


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
    args = {**CALL, **overrides}
    return [[ToolCallEvent(ToolCall("c1", "generate_image", args)), Done(10, 5)], [TextDelta("done"), Done(1, 1)]]


def _agent(
    ctx: ToolContext,
    tmp_path: Path,
    decisions: list[Decision] | None = None,
    *,
    mode: Mode = Mode.BUILD,
    rules: Rules | None = None,
    script: list[list[ProviderEvent | Gate]] | None = None,
    checkpoints: CheckpointStore | None = None,
) -> tuple[Agent, ScriptedProvider, RecordingApprover]:

    folder = tmp_path / "bin"
    folder.mkdir(exist_ok=True)
    generator = MfluxGenerator(fake_mflux(folder), "x/y", 20, Guardrails.off(ctx.workspace))
    provider = ScriptedProvider(script or _script(), context_window=100_000)
    approver = RecordingApprover(decisions)
    agent = Agent(
        provider,
        [*default_tools(), GenerateImageTool(generator)],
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


async def _run(agent: Agent) -> list[AgentEvent]:
    events: list[AgentEvent] = []
    await agent.run_turn("go", events.append)
    return events


def _tool_message(agent: Agent) -> str:
    return next(m.content for m in agent.history if m.role == "tool")


def _rules(workspace: Path, tmp_path: Path, **settings: list[str]) -> Rules:
    (workspace / ".agent").mkdir(exist_ok=True)
    path = tmp_path / "global.json"
    import json

    path.write_text(json.dumps({"permissions": settings}))
    return prepare(workspace, path, TrustStore(tmp_path / "trust.json"), {}).rules


async def test_undo_works_from_the_file_log_without_checkpoints(ctx: ToolContext, tmp_path: Path, workspace: Path) -> None:
    agent, _, _ = _agent(ctx, tmp_path, [ONCE])
    events = await _run(agent)
    assert (workspace / "icon.png").exists()
    await agent.undo(events.append)
    assert not (workspace / "icon.png").exists()
