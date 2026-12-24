"""One chat of an editor: its own runtime, a live session (`SessionHost`) and the port that drives it. Engine events go
out as ACP updates, in order; approvals go to the editor, and only an allow option it was offered approves."""

from __future__ import annotations

import asyncio
import contextlib
import os
import re
import sys
from collections.abc import Callable, Coroutine, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from acp import RequestError
from acp.agent.connection import AgentSideConnection
from acp.schema import AllowedOutcome, PermissionOption, PromptResponse

from engine.acp import updates as up
from engine.acp.prompt import Block, prompt_text
from engine.approval import ApplyDecision, ApplyRequest, ApprovalRequest, Choice, Decision
from engine.events import AgentEvent, AssistantText, Notice, TaskProgress, TodosChanged, ToolFinished, ToolStarted
from engine.headless import launch_notices
from engine.host.asks import AskEvent, AskResolved
from engine.host.events import JobEventsDone, ModeChanged, ProviderState, TurnOutcome
from engine.host.port import LocalPort
from engine.host.session import SessionHost
from engine.loop import close_recorder
from engine.mentions_index import FileIndex
from engine.mode import Mode
from engine.runtime import Runtime
from engine.session import FileRecorder, new_ulid, sessions_root, workspace_dir

RuntimeFactory = Callable[[Path], Runtime]

SEND_GRACE = 1.0  # seconds a closing session's last updates get to reach an editor that may have stopped reading
NO_ANSWER = "the editor gave no answer"
HOOK_BLOCK = re.compile(r"hook UserPromptSubmit \(\w+\) blocked\b")  # how `Hooks.notices` says a prompt was blocked


class OpenError(Exception):
    """A session could not be opened. Its text may hold anything: it is redacted before it is sent."""


def refused(reason: str) -> RequestError:
    return RequestError.invalid_request({"details": reason})


def invalid(reason: str) -> RequestError:
    return RequestError.invalid_params({"details": reason})


def log(text: str) -> None:
    """One line on stderr (never the protocol's stream). The caller redacts it."""
    with contextlib.suppress(Exception):
        print(f"agent acp: {text}", file=sys.stderr, flush=True)


@dataclass
class _Call:
    """A tool call the editor was told about and that has not ended."""

    id: str  # ours: a provider may repeat its own in every turn
    name: str
    title: str
    started: ToolStarted
    shown: bool = True  # False: a subagent's call, which is only a line of its `task` call until it asks something
    lines: list[str] = field(default_factory=list)  # a `task` call's own calls, one line each
    changes: list[up.Content] = field(default_factory=list)  # and what they changed
    paths: list[str] = field(default_factory=list)  # in these files
    children: dict[str, tuple[_Call, int]] = field(default_factory=dict)  # those still open, each with its line
    count: int = 0


@dataclass
class _Turn:
    end: asyncio.Future[PromptResponse | RequestError]
    cancelled: bool = False
    problem: str | None = None  # why the provider is not ready
    errors: list[str] = field(default_factory=list)  # held back: the last one is the error of a turn that fails
    blocked: str | None = None  # the notice of the hook that blocked the prompt


async def _build(factory: RuntimeFactory, root: Path) -> Runtime:
    """The runtime, built in a thread (it runs a loop of its own). Cancelled meanwhile: it is thrown away once built."""
    building = asyncio.get_running_loop().run_in_executor(None, factory, root)

    def discard(built: asyncio.Future[Runtime]) -> None:
        if not built.cancelled() and built.exception() is None:
            built.result().kill_all()

    try:
        return await asyncio.shield(building)
    except asyncio.CancelledError:
        building.add_done_callback(discard)
        raise


class AcpSession:
    def __init__(self, rt: Runtime, conn: AgentSideConnection, *, notices: bool) -> None:
        self.rt = rt
        self.root = rt.root
        self.id = new_ulid()
        self.clean = up.Clean(rt.guard)
        self._conn = conn
        self._notices = notices  # the editor shows notices; else warnings are messages
        self._known = asyncio.Event()  # the editor has the session's id: updates may go out
        self._turn: _Turn | None = None
        self._calls: dict[str, _Call] = {}  # the open calls, by the engine's id
        self._asks: dict[str, asyncio.Task[None]] = {}
        self._tasks: set[asyncio.Task[None]] = set()
        self._count = 0
        self._message = ""  # the id of the reply being streamed; empty: the next piece starts a new one
        self._closed = False
        self._closing: asyncio.Task[None] | None = None
        self._loop = asyncio.get_running_loop()
        folder = workspace_dir(sessions_root(rt.settings.sessions_dir), rt.root)
        self.host = SessionHost(
            rt.agent_factory,
            rt.provider,
            rt.root,
            window_cap=rt.settings.num_ctx,
            store=rt.store,
            recorder_factory=lambda: FileRecorder(folder, rt.root, session_id=new_ulid()),
            catalog=rt.catalog,
            vision=rt.vision,
            guard=rt.guard,
            permissions=rt.permissions.rules,
            hooks=rt.hooks,
        )
        old = self.host.agent.reset(recorder=FileRecorder(folder, rt.root, session_id=self.id))
        if old is not None:
            close_recorder(old)  # never written: the runtime's lazy recorder
        self.host.agent.set_mode(Mode.BUILD)
        self.host.not_ready = True  # the first prompt asks the provider first, so its problem is the prompt's error
        self.port = LocalPort(self.host, FileIndex(rt.root, rt.guard))
        self._hooks: asyncio.Task[None] | None = None

    @classmethod
    async def open(
        cls, root: Path, conn: AgentSideConnection, factory: RuntimeFactory, *, notices: bool, warnings: Sequence[str] = ()
    ) -> AcpSession:
        """A new saved session in `root` (a folder that exists). `warnings` are said with the launch's own."""
        try:
            rt = await _build(factory, root)
        except Exception as exc:
            raise OpenError(f"Could not open the session: {exc}") from None
        session: AcpSession | None = None
        try:
            session = cls(rt, conn, notices=notices)
            session._start(warnings)
            return session
        except BaseException as exc:
            if session is not None:
                await session.close()
            else:
                with contextlib.suppress(Exception):
                    await rt.close()
                rt.kill_all()
            if isinstance(exc, Exception):
                raise OpenError(f"Could not open the session: {exc}") from None
            raise

    def _start(self, warnings: Sequence[str]) -> None:
        rt, bus = self.rt, self.host.bus
        self.port.subscribe(self._on_event, self._on_ask)
        said: list[str] = []

        def collect(event: AgentEvent) -> None:
            if isinstance(event, Notice) and event.level == "warn":
                said.append(event.text)
            else:
                bus.publish(event)

        launch_notices(rt, collect)
        said += warnings
        if said:  # one message for all of it, not one each
            bus.publish(Notice("warn", "\n".join(said)))
        rt.config_guard.attach_loop(self._loop)
        rt.config_guard.listen(self._config_changed)
        rt.mcp.listen(self._mcp_event)
        rt.mcp.start()  # the trusted ones only
        self.host.expect_hooks()  # a cancel from now on reaches them
        self._hooks = self._spawn(self._session_start())

    def _spawn(self, work: Coroutine[Any, Any, None]) -> asyncio.Task[None]:
        task = self._loop.create_task(work)
        self._tasks.add(task)
        task.add_done_callback(self._tasks.discard)
        return task

    async def _session_start(self) -> None:
        for event in await self.host.session_started("startup"):
            self.host.bus.publish(event)

    def known(self) -> None:
        """The editor has the session's id: what was held for it goes out now."""
        self._known.set()

    # warnings from outside a turn, from any thread

    def _soon(self, level: str, text: str) -> None:
        if self._closed:
            raise RuntimeError("the session is closed")  # the config guard keeps what nobody heard
        self._loop.call_soon_threadsafe(self.host.bus.publish, Notice(level, text))  # ty: ignore[invalid-argument-type]

    def _config_changed(self, text: str) -> None:
        self._soon("warn", text)

    def _mcp_event(self, event: tuple[str, str, str]) -> None:
        kind, server, text = event
        name = f"mcp {server}" if server else "mcp"
        line = {"ready": f"{name} ready · {text}", "failed": f"{name} failed: {text}", "exited": f"{name} exited: {text}"}
        self._soon("info" if kind == "ready" else "warn", line.get(kind, f"{name}: {text}" if server else text))

    # a turn

    async def prompt(self, blocks: Sequence[Block]) -> PromptResponse:
        if self._closed:
            raise refused("the session is closed")
        if self._turn is not None:
            raise refused("busy: a turn is already running in this session")
        turn = self._turn = _Turn(self._loop.create_future())
        try:
            text = await asyncio.to_thread(prompt_text, blocks, self.root)
            if not text.strip():
                raise refused("the prompt is empty")
            if self._hooks is not None and not self._hooks.done():
                await asyncio.wait({self._hooks})
            if not turn.cancelled:
                sent = self.port.send(text)
                if sent.status != "started":
                    raise refused(self.clean(sent.reason) or "the prompt was not accepted")
        except BaseException:
            self._turn = None
            raise
        if turn.cancelled and not self.host.turn_active:  # before it was sent
            try:
                await self.host.bus.drained()
            finally:
                self._turn = None
            return PromptResponse(stop_reason="cancelled")
        try:
            end = await asyncio.shield(turn.end)
        except asyncio.CancelledError:  # the request itself was cancelled: so is the turn
            self.cancel()
            raise
        if isinstance(end, RequestError):
            raise end
        return end

    def cancel(self) -> None:
        """Stop the running turn; with none running it does nothing."""
        if self._turn is not None:
            self._turn.cancelled = True
            self.host.interrupt()

    def set_mode(self, mode_id: str) -> None:
        try:
            mode = Mode(mode_id)
        except ValueError:
            raise invalid(f"unknown mode; use {', '.join(Mode)}") from None
        self.port.set_mode(mode)

    async def _finished(self, turn: _Turn, outcome: TurnOutcome) -> PromptResponse | RequestError:
        """What the prompt is answered with, once everything held back was sent."""
        end: PromptResponse | RequestError
        errors = turn.errors
        if turn.cancelled or outcome.status == "interrupted":
            end = PromptResponse(stop_reason="cancelled")
        elif outcome.status == "done":
            end = PromptResponse(stop_reason="end_turn")
        elif outcome.status == "step_limit":
            end = PromptResponse(stop_reason="max_turn_requests")
        elif outcome.delivered or outcome.status == "error":
            text = errors.pop() if errors else "the turn ended with an error"
            end = RequestError(-32603, self.clean(text))
        elif turn.problem is not None:
            end = RequestError(-32603, self.clean(turn.problem))
        elif turn.blocked is not None:
            end = PromptResponse(stop_reason="refusal")
            if not self._notices:  # else it was shown as it came
                await self._show("warn", turn.blocked)
        else:  # preparing the prompt failed
            text = errors.pop() if errors else "the prompt failed before it reached the model"
            end = RequestError(-32603, self.clean(text))
        for text in errors:
            await self._show("error", text)
        return end

    async def _outcome(self, outcome: TurnOutcome) -> None:
        turn = self._turn
        end: PromptResponse | RequestError = RequestError(-32603, "the turn ended with an error")
        try:
            if turn is not None:
                end = await self._finished(turn, outcome)
        finally:
            self.port.outcome_applied(outcome.ack)  # always: until then the host accepts nothing new
            if turn is not None:
                self._turn = None
                if not turn.end.done():
                    turn.end.set_result(end)

    # events

    async def _send(self, update: Any) -> None:
        with contextlib.suppress(OSError):  # the editor is gone: the turn ends on its own, or with the process
            await self._conn.session_update(session_id=self.id, update=update)

    async def _show(self, level: str, text: str) -> None:
        if self._notices:
            await self._send(up.notice(level, self.clean(text)))
        elif level != "info":
            lead = "\n\n" if self._message else ""  # for an editor that joins messages
            self._message = ""
            await self._send(up.message(lead + up.notice_text(level, self.clean(text)), new_ulid()))

    async def _on_event(self, event: object) -> None:
        await self._known.wait()
        match event:
            case AssistantText(delta):
                if delta:
                    self._message = self._message or new_ulid()
                    # Not redacted, as in the terminal app: a secret can be split over pieces, and code would be garbled.
                    await self._send(up.message(up.sendable(delta), self._message))
            case ToolStarted():
                self._count += 1
                self._message = ""
                call = self._calls[event.call_id] = _Call(
                    f"call-{self._count}", event.name, up.title(event.label, self.clean), event
                )
                await self._send(up.tool_started(call.id, event, self.clean))
            case ToolFinished():
                if (call := self._calls.pop(event.call_id, None)) is not None:
                    before = up.task_content(call.lines, call.changes)
                    await self._send(up.tool_finished(call.id, call.name, event, self.root, self.clean, before, call.paths))
            case TaskProgress(call_id, child):
                if (parent := self._calls.get(call_id)) is not None:
                    await self._child(parent, child)
            case TodosChanged(items):
                await self._send(up.plan(items, self.clean))
            case Notice(level, text):
                await self._notice(level, text)
            case ProviderState(problem) if problem is not None:
                if self._turn is not None:
                    self._turn.problem = problem
                else:
                    await self._show("warn", problem)
            case ModeChanged(mode):
                for update in up.mode_changed(mode):
                    await self._send(update)
            case AskResolved(ask_id, by):
                if (asking := self._asks.pop(ask_id, None)) is not None and not by:  # withdrawn
                    asking.cancel()
            case JobEventsDone():
                await self._end_calls()
            case TurnOutcome():
                await self._outcome(event)

    async def _notice(self, level: str, text: str) -> None:
        turn = self._turn
        if turn is not None and level == "error":
            turn.errors.append(text)
        else:
            if turn is not None and level == "info" and HOOK_BLOCK.match(text):
                turn.blocked = text
            await self._show(level, text)

    async def _child(self, parent: _Call, event: object) -> None:
        """A subagent's own call, as a line of its `task` call."""
        if isinstance(event, ToolStarted):
            parent.count += 1
            name = up.title(event.label, self.clean)
            call = _Call(f"{parent.id}/{parent.count}", event.name, name, event, shown=False)
            parent.children[event.call_id] = (call, len(parent.lines))
            parent.lines.append(up.child_line(event, name, event.name, self.clean))
        elif isinstance(event, ToolFinished) and (open_call := parent.children.pop(event.call_id, None)) is not None:
            call, line = open_call
            parent.lines[line] = up.child_line(event, call.title, call.name, self.clean)
            if event.applied:
                parent.changes += up.edits_of(call.name, event.preview, self.root, self.clean)
                parent.paths += up.paths_of(call.name, event.preview, self.root, self.clean)
            if call.shown:
                await self._send(up.tool_finished(call.id, call.name, event, self.root, self.clean))
        elif isinstance(event, Notice) and event.level == "warn":  # an error shows in the call's result
            parent.lines.append(f"! {self.clean(event.text)}")
        else:
            return
        await self._send(up.task_progress(parent.id, parent.lines, parent.changes, parent.paths))

    async def _end_calls(self) -> None:
        """Calls the turn's end cut short get no end of their own from the engine."""
        calls, self._calls = list(self._calls.values()), {}
        for call in calls:
            for child, _ in call.children.values():
                if child.shown:
                    await self._send(up.tool_ended(child.id))
            await self._send(up.tool_ended(call.id))

    # approvals

    def _open_call(self) -> _Call | None:
        """The call that is asking: tool calls run one at a time, so it is the last one still open."""
        if not self._calls:
            return None
        call = next(reversed(self._calls.values()))
        return next(reversed(call.children.values()))[0] if call.children else call

    def _on_ask(self, event: AskEvent) -> None:
        request = event.request
        if not isinstance(request, ApprovalRequest):  # neither is asked here: no trust and no `tasks` from an editor
            self.port.answer(event.ask_id, ApplyDecision(()) if isinstance(request, ApplyRequest) else False)
            return
        self._asks[event.ask_id] = self._spawn(self._ask(event.ask_id, request, self._open_call()))

    async def _ask(self, ask_id: str, request: ApprovalRequest, call: _Call | None) -> None:
        decision = Decision(Choice.DENY, NO_ANSWER)
        try:
            decision = await self._decide(ask_id, request, call)
        except Exception as exc:  # an error, a broken answer, a lost connection
            log(f"an approval request failed ({type(exc).__name__}): denied")
        finally:
            if self.port.answer(ask_id, decision) == "invalid":  # it must not stay open
                self.port.answer(ask_id, Decision(Choice.DENY))

    async def _decide(self, ask_id: str, request: ApprovalRequest, call: _Call | None) -> Decision:
        if call is not None and not call.shown:  # a subagent's: the editor has not heard of it yet
            call.shown = True
            await self._send(up.tool_started(call.id, call.started, self.clean))
        options = [PermissionOption(option_id="once", name="Allow once", kind="allow_once")]
        if request.allow_always:
            options.append(PermissionOption(option_id="always", name="Always in this chat", kind="allow_always"))
        options.append(PermissionOption(option_id="deny", name="Deny", kind="reject_once"))
        response = await self._conn.request_permission(
            session_id=self.id,
            tool_call=up.approval(call.id if call is not None else f"ask-{ask_id}", request, self.root, self.clean),
            options=options,
        )
        chosen = response.outcome.option_id if isinstance(response.outcome, AllowedOutcome) else ""
        if chosen == "once":
            return Decision(Choice.ONCE)
        if chosen == "always" and request.allow_always:
            return Decision(Choice.ALWAYS)
        return Decision(Choice.DENY)

    # the end

    async def close(self) -> None:
        """Stop the turn and every process, free the lock. Safe to call twice, and it goes on when its caller is
        cancelled. Never raises but for that."""
        if self._closing is None:
            self._closed = True
            self._closing = self._loop.create_task(self._close())
        await asyncio.shield(self._closing)

    async def _close(self) -> None:
        with contextlib.suppress(Exception):
            self.rt.config_guard.unlisten(self._config_changed)
        try:
            self.cancel()
            stopping = self._loop.create_task(self.host.aclose())
            await asyncio.wait({stopping}, timeout=SEND_GRACE)
            await self.port.close()  # the host no longer waits for an editor that does not read
            await asyncio.wait({stopping})
            if (turn := self._turn) is not None and not turn.end.done():
                turn.end.set_result(PromptResponse(stop_reason="cancelled"))
            tasks = list(self._tasks)
            for task in tasks:
                task.cancel()
            if tasks:
                await asyncio.wait(tasks)
        except Exception as exc:
            log(f"closing a session failed ({type(exc).__name__})")
        self.release()
        try:
            await self.rt.close()
        except Exception as exc:
            log(f"closing a session failed ({type(exc).__name__})")
        finally:
            self.kill()
        for text in self.rt.config_guard.undelivered():  # what the last checks saw
            log(f"warning: {self.clean(text)}")

    def release(self) -> None:
        """Write what is left of the session and give up its lock."""
        with contextlib.suppress(Exception):
            self.host.agent.close()

    def kill(self) -> None:
        """Kill whatever `close` did not stop. Any thread; a no-op once it ran."""
        with contextlib.suppress(Exception):
            self.rt.kill_all()


def check_folder(cwd: str) -> Path:
    if not os.path.isabs(cwd):
        raise invalid("cwd must be an absolute path")
    if not os.path.isdir(cwd):
        raise invalid("cwd does not exist or is not a folder")
    return Path(os.path.realpath(cwd))
