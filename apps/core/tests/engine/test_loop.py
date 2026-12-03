from __future__ import annotations

from datetime import date
from pathlib import Path
from typing import Any, ClassVar

import pytest
from core.engine.events import (
    AgentEvent,
)
from core.engine.loop import Agent
from core.engine.provider.base import Done, Message, ProviderEvent, TextDelta, ToolCall, ToolCallEvent
from core.engine.tools import default_tools
from core.engine.tools.base import Prepared, Tool, ToolContext, ToolResult
from core.testing.fakes import Gate, RecordingApprover, ScriptedProvider

TODAY = date(2026, 11, 12)

# The system prompt and tool specs alone take about 1,150 tokens, so the window must be above that.
WINDOW = 2000


class Events:
    """An EventSink that keeps what it was given."""

    def __init__(self) -> None:
        self.items: list[AgentEvent] = []

    def __call__(self, event: AgentEvent) -> None:
        self.items.append(event)

    def of(self, kind: type) -> list[Any]:
        return [e for e in self.items if isinstance(e, kind)]

    @property
    def last(self) -> AgentEvent:
        return self.items[-1]


class BigTool(Tool):
    name: ClassVar[str] = "big"
    description: ClassVar[str] = "Returns 100,000 characters."
    parameters: ClassVar[dict[str, Any]] = {"type": "object", "properties": {}, "required": []}

    async def prepare(self, args: dict[str, Any], ctx: ToolContext) -> Prepared | ToolResult:
        return ToolResult("x" * 100_000, summary="100000 chars")


class BoomTool(Tool):
    name: ClassVar[str] = "boom"
    description: ClassVar[str] = "Always raises."
    parameters: ClassVar[dict[str, Any]] = {"type": "object", "properties": {}, "required": []}

    async def prepare(self, args: dict[str, Any], ctx: ToolContext) -> Prepared | ToolResult:
        raise RuntimeError("disk on fire")


class BoomOnExecuteTool(Tool):
    name: ClassVar[str] = "boom_exec"
    description: ClassVar[str] = "Raises while executing."
    parameters: ClassVar[dict[str, Any]] = {"type": "object", "properties": {}, "required": []}
    needs_approval: ClassVar[bool] = True

    async def prepare(self, args: dict[str, Any], ctx: ToolContext) -> Prepared | ToolResult:
        async def execute() -> ToolResult:
            raise RuntimeError("late failure")

        return Prepared(None, execute)


@pytest.fixture
def workspace(tmp_path: Path) -> Path:
    root = tmp_path / "ws"
    root.mkdir()
    (root / "a.py").write_text("print('hi')\n")
    return root.resolve()


@pytest.fixture
def ctx(workspace: Path) -> ToolContext:
    return ToolContext(workspace=workspace, bash_timeout=5.0)


def make_agent(
    ctx: ToolContext,
    script: list[list[ProviderEvent | Gate]],
    approver: RecordingApprover | None = None,
    max_steps: int = 25,
    extra_tools: list[Tool] | None = None,
) -> tuple[Agent, ScriptedProvider, RecordingApprover]:
    provider = ScriptedProvider(script, context_window=WINDOW)
    approver = approver or RecordingApprover()
    agent = Agent(provider, [*default_tools(), *(extra_tools or [])], approver, ctx, max_steps, today=lambda: TODAY)
    return agent, provider, approver


def call(name: str, call_id: str = "c1", **arguments: Any) -> ToolCallEvent:
    return ToolCallEvent(ToolCall(call_id, name, arguments))


def reply(*events: ProviderEvent | Gate) -> list[ProviderEvent | Gate]:
    return [*events, Done(10, 5)]


def tool_messages(agent: Agent) -> list[Message]:
    return [m for m in agent.history if m.role == "tool"]


# --- AC6: the basic loop ---------------------------------------------------------------------




# --- AC7: step limit -------------------------------------------------------------------------


# --- AC10: bad calls -------------------------------------------------------------------------




# --- NFR4: a failing tool never escapes ------------------------------------------------------




# --- AC15: output limit ----------------------------------------------------------------------


# --- AC17: approvals -------------------------------------------------------------------------


def _edit(new: str = "print('bye')", call_id: str = "c1") -> ToolCallEvent:
    return call("edit", call_id, path="a.py", old_string="print('hi')", new_string=new)






# --- AC18: modes -----------------------------------------------------------------------------




# --- AC5 loop part: provider errors ----------------------------------------------------------


# --- N1: an approval answer that is not an allow is a denial ---------------------------------


# --- N7: plan mode matches tool names exactly ------------------------------------------------


# --- S3: one turn at a time ------------------------------------------------------------------






# --- N4: a surprise never escapes run_turn ---------------------------------------------------


class BreakingProvider:
    """Breaks the provider contract: raises mid-stream instead of yielding ProviderError."""

    model = "broken"
    context_window = 2000

    async def stream(self, messages: Any, tools: Any) -> Any:
        yield TextDelta("half")
        raise RuntimeError("socket exploded")

    async def check(self) -> str | None:
        return None




def _raise_once(real: Any) -> Any:
    state = {"raised": False}

    def build(*args: Any, **kwargs: Any) -> str:
        if not state["raised"]:
            state["raised"] = True
            raise RuntimeError("prompt broke")
        return real(*args, **kwargs)

    return build


