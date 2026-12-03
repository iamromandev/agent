"""Formatters after write/edit inside the loop: the note, undo, ordering before the LSP block, Esc, and who never gets it."""

from __future__ import annotations

import os
from datetime import date
from pathlib import Path

import pytest
from core.engine.approval import Choice, Decision
from core.engine.events import AgentEvent, EventSink
from core.engine.format.config import FormatSetup, FormatterSpec
from core.engine.format.runner import FormatHub
from core.engine.guardrails.setup import prepare as prepare_guard
from core.engine.loop import Agent
from core.engine.lsp import server as server_module
from core.engine.lsp.config import LspSetup, ServerSpec
from core.engine.lsp.hub import LspHub
from core.engine.provider.base import Done, ProviderEvent, TextDelta, ToolCall, ToolCallEvent
from core.engine.tools import default_tools
from core.engine.tools.base import ToolContext
from core.testing.fakes import Gate, MemoryRecorder, RecordingApprover, ScriptedProvider
from core.testing.format_fakes import fake_formatter
from core.testing.lsp_fakes import fake_lsp

ONCE = Decision(Choice.ONCE)
Script = list[list[ProviderEvent | Gate]]


def call(call_id: str, name: str, **args: object) -> list[ProviderEvent | Gate]:
    return [ToolCallEvent(ToolCall(call_id, name, dict(args))), Done(10, 5)]


def done() -> list[ProviderEvent | Gate]:
    return [TextDelta("done"), Done(1, 1)]


@pytest.fixture(autouse=True)
def _env(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setattr(server_module, "QUIET", 0.1)
    monkeypatch.setenv("FAKE_FORMAT_DUMP", str(tmp_path / "fmt.jsonl"))
    monkeypatch.setenv("FAKE_LSP_DUMP", str(tmp_path / "lsp.jsonl"))


@pytest.fixture
def workspace(tmp_path: Path) -> Path:
    root = tmp_path / "ws"
    root.mkdir()
    (root / "a.txt").write_text("hello\n")
    return root.resolve()


@pytest.fixture
def ctx(workspace: Path, tmp_path: Path) -> ToolContext:
    return ToolContext(workspace, 5.0, guard=prepare_guard(workspace, None, None, {}, home=tmp_path / "home"))


def fmt_hub(tmp_path: Path, ctx: ToolContext, mode: str = "upper", timeout: float = 5) -> FormatHub:
    folder = tmp_path / "bin"
    folder.mkdir(exist_ok=True)
    spec = FormatterSpec("fmt", (str(fake_formatter(folder, "fmt", mode)), "{file}"), frozenset({".txt"}), {}, "global")
    assert ctx.guard is not None
    return FormatHub(FormatSetup(True, (spec,), (), ()), ctx.workspace, ctx.guard, timeout=timeout)


def make(ctx: ToolContext, script: Script, hub: FormatHub | None, *, writes: int = 1, lsp: LspHub | None = None, subagent: str = "") -> Agent:
    return Agent(
        ScriptedProvider(script, context_window=100_000),
        default_tools(),
        RecordingApprover([ONCE] * (writes + 2)),
        ctx,
        25,
        today=lambda: date(2026, 11, 14),
        recorder=MemoryRecorder(),
        format=hub,
        lsp=lsp,
        subagent=subagent,
    )


async def run(agent: Agent) -> list[AgentEvent]:
    events: list[AgentEvent] = []
    await agent.run_turn("go", events.append)
    return events


def result_of(agent: Agent, call_id: str = "c1") -> str:
    return next(m.content for m in agent.history if m.role == "tool" and m.tool_call_id == call_id)


WRITE = call("c1", "write", path="a.txt", content="one\ntwo\n")














async def test_ac8_the_language_server_gets_the_formatted_text(ctx: ToolContext, workspace: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    folder = tmp_path / "lspbin"
    folder.mkdir()
    spec = ServerSpec("ty", str(fake_lsp(folder, "ty")), (), frozenset({".txt"}), {}, "global")
    lsp = LspHub(LspSetup(True, False, (spec,), ()), workspace, dict(os.environ), wait=3, start_wait=5, max_lines=20)
    seen: list[str] = []
    original = lsp.block

    async def spy(path: Path, text: str, emit: EventSink, budget: int) -> str:
        seen.append(text)
        return await original(path, text, emit, budget)

    monkeypatch.setattr(lsp, "block", spy)
    agent = make(ctx, [WRITE, done()], fmt_hub(tmp_path, ctx), lsp=lsp)
    await run(agent)
    assert seen == ["ONE\nTWO\n"]
    await lsp.close()










