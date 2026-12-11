"""`AgentOperation`: the engine's side of `sdk.operations.Operation`, over the main agent.

A plugin's operation (a `/workflow` run today) gets the main agent's model, tools, rules, hooks, undo log and approver
without importing any of them. Every text it passes is raw: this class redacts it (nothing of it when redaction fails)
and writes out control characters before anything reaches the screen.
"""

from __future__ import annotations

import contextlib
from collections.abc import AsyncGenerator, Callable, Collection, Mapping, Sequence
from typing import Any, Literal

from sdk.events import ToolProgress
from sdk.guardrails.setup import guard_of
from sdk.operations import UndoUnit
from sdk.provider import Message, ProviderError, ToolCall
from sdk.text import escape, escape_display
from sdk.tools.base import Preview, Tool, ToolContext, ToolResult

from engine.approval import ApprovalRequest, Choice
from engine.events import EventSink, Notice, OperationLine, OperationStatus, TaskProgress
from engine.loop import Agent
from engine.mode import Mode

STATUS_LIMIT = 100  # characters of the status line, as `CommandHost.status`
LABEL_LIMIT = 80
RAW_LIMIT = 4000  # characters of a plugin text looked at before it is redacted
ENDED = "operation has ended"
PLAN_WITHHELD = "the plan could not be shown (redaction failed)"


class AgentOperation:
    def __init__(self, agent: Agent, emit: EventSink, label: str) -> None:
        self._agent = agent
        self._emit = emit
        self.ctx: ToolContext = agent.ctx
        self._label = self._line(label, LABEL_LIMIT, "operation")
        self._closed = False
        self._approved: set[str] = set()  # tool-call ids the user allowed in this operation's plan dialog
        self._child: Agent | None = None

    # -- text safety ---------------------------------------------------------------------------

    def _redacted(self, text: str) -> str | None:
        try:
            return guard_of(self.ctx).redactor.redact(text)[0]
        except Exception:
            return None

    @staticmethod
    def _escaped(text: str) -> str:
        """Control characters written out, line by line; tabs stay."""
        return "\n".join("\t".join(escape_display(part) for part in line.split("\t")) for line in text.split("\n"))

    def _safe(self, text: str, withheld: str = "") -> str:
        redacted = self._redacted(text)
        return withheld if redacted is None else self._escaped(redacted)

    def _line(self, text: object, limit: int, withheld: str = "") -> str:
        """Bound, redact (`withheld` when that fails), flatten to one line, cut, then escape: a secret is never split by
        the cut and an escape never is either."""
        redacted = self._redacted(str(text)[:RAW_LIMIT])
        return withheld if redacted is None else escape_display(" ".join(redacted.split())[:limit])

    def close(self) -> None:
        """The job is over: nothing it kept can run a call, ask the model or open a dialog any more."""
        self._closed = True
        self._approved.clear()
        self._child = None

    def _open(self) -> None:
        if self._closed:
            raise RuntimeError(ENDED)

    # -- the contract --------------------------------------------------------------------------

    def tools(self) -> Sequence[Tool]:
        return self._agent.all_tools()

    def denied(self, tool: Tool, args: Mapping[str, Any]) -> str | None:
        verdict = self._agent.rules.deny(tool.name, args, tool.grant_arg)
        if verdict is None:
            return None
        return f"denied by rule {escape(verdict.rule.text)} ({verdict.source})"  # the rule text came from a file

    def plan_mode(self) -> bool:
        return self._agent.mode is Mode.PLAN

    @contextlib.asynccontextmanager
    async def unit(self, prompt: str) -> AsyncGenerator[UndoUnit]:
        self._open()
        async with self._agent.operation(prompt, self._emit) as op:
            yield op

    async def ask(self, messages: Sequence[Message]) -> str | ProviderError:
        self._open()
        return await self._agent.ask_aside(list(messages))

    async def approve(self, title: str, text: str, ids: Collection[str]) -> bool:
        self._open()
        shown = self._safe(title)
        body = self._safe(text, PLAN_WITHHELD)
        request = ApprovalRequest(self._label, shown, Preview("content", shown, body), allow_always=False)
        decision = await self._agent.approver.ask(request)
        if self._closed or decision.choice is not Choice.ONCE:
            return False
        self._approved.update(ids)
        return True

    def _runner(self) -> Agent:
        """The agent that runs the calls: the main agent's rules, grants, hooks, guard and undo log, its own history.
        It skips the approval dialog for exactly the calls this operation's plan dialog allowed, nothing else."""
        if self._child is None:
            agent = self._agent
            child = Agent(
                agent.provider,
                list(self.tools()),
                agent.approver,
                self.ctx,
                agent.max_steps,
                today=agent.today,
                recorder=None,
                role="task",
                vision=agent.vision,
                rules=agent.rules,
                watch=agent.watch,
                hooks=agent.hooks,
                subagent=self._label,
                mode_source=lambda: agent.mode,
                undo=agent.undo_log,
                approved_calls=lambda call: call.id in self._approved,
            )
            child.grants = agent.grants
            self._child = child
        return self._child

    async def call(self, call: ToolCall, progress: Callable[[str], None]) -> ToolResult:
        self._open()
        def sink(event: Any) -> None:
            match event:
                case TaskProgress(_, ToolProgress(text)):
                    progress(text)
                case Notice(level, text):
                    self.line("info" if level == "info" else "warn", text)

        return await self._runner().run_call(call, sink)

    def status(self, text: str | None) -> None:
        if self._closed:
            return
        self._emit(OperationStatus("" if text is None else self._line(text, STATUS_LIMIT)))

    def line(self, level: Literal["info", "warn", "error"], text: str) -> None:
        if self._closed:
            return
        self._emit(OperationLine(level if level in ("info", "warn", "error") else "info", self._safe(text)))
