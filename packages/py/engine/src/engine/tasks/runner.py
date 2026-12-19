"""The `tasks` tool: several write-capable child agents at once, each in a private copy of the workspace.

The jobs run and are reported (`/diff` list format); nothing reaches the workspace until the user ticks jobs in the
apply dialog (`ApplyRequest`), and then `apply.py` writes them as part of the calling turn, so one `/undo` reverses
them."""

from __future__ import annotations

import asyncio
import dataclasses
from collections.abc import Callable
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, ClassVar

from sdk.events import ToolProgress
from sdk.guardrails.setup import guard_of
from sdk.text import escape, escape_display
from sdk.tools.base import Prepared, Tool, ToolContext, ToolResult
from sdk.tools.text import TOOL_OUTPUT_LIMIT

from engine.agents.loader import AgentDef, Agents
from engine.approval import ApplyJob, ApplyRequest
from engine.events import (
    AgentEvent,
    AssistantText,
    Notice,
    ToolFinished,
    ToolStarted,
    TurnEnded,
    UsageUpdate,
)
from engine.mode import Mode
from engine.task import AGENT_REPORT_HEADER, NO_REPORT, REPORT_HEADER
from engine.tasks.apply import ApplyReport, ChosenJob, apply_jobs
from engine.tasks.serial import SerialApprover
from engine.tasks.worktree import Worktree, WorktreeError, WorktreeStore
from engine.tools.fs import EditTool, ReadTool, WriteTool
from engine.tools.search import GlobTool, GrepTool
from engine.tools.shell import BashTool
from engine.turn_diff import DiffItem

if TYPE_CHECKING:
    from engine.loop import Agent

MAX_JOBS = 8
MAX_FILES_LISTED = 200
MAX_DESCRIPTION = 80
APPLY_RESERVE = 2_000  # characters of the result kept for the apply text
MAX_SKIPS_LISTED = 20
FILES_HEADER = "[files changed by the subagent: untrusted names]"
ROLE = (
    "You are a coding subagent working on one job inside a private copy of the project. Read, search, edit and run "
    "commands as the job needs, then finish with a short report of what you changed and found: it is all the "
    "caller sees besides the file list. Your changes stay in your copy; do not try to change files outside it."
)
CHILD_TOOLS = ("read", "glob", "grep", "write", "edit", "bash")
DEFAULT_TOOLS = ("read", "glob", "grep")  # a custom agent without a `tools:` list, as for `task`


@dataclass
class _Outcome:
    index: int
    description: str
    worktree: Worktree | None = None
    status: str = "cancelled"  # done | failed: <reason> | cancelled | step limit
    report: str = ""
    header: str = REPORT_HEADER
    items: tuple[DiffItem, ...] = ()
    end: str | None = None  # the copy's end snapshot, when it was taken
    diff_error: str = ""
    finished: bool = False  # the job ran to an end (any status but waiting or cancelled before it started)


def label_event(number: int, event: AgentEvent) -> AgentEvent:
    """A child's event as the transcript block of the `tasks` call shows it: its calls carry `job <n>:` and an id of
    their own (two children both start with the call id `b1`), and its notices say which job they came from."""
    match event:
        case ToolStarted():
            return dataclasses.replace(event, call_id=f"job{number}:{event.call_id}", label=f"job {number}: {event.label}")
        case ToolFinished():
            return dataclasses.replace(event, call_id=f"job{number}:{event.call_id}")
        case Notice(level, text):
            return Notice(level, f"job {number}: {text}")
        case _:
            return event


def format_item(item: DiffItem) -> str:
    """One changed file as `/diff` lists it: `M a.py +3 -1` with U+2212 for the minus, `A i.png (binary)`."""
    parts = [item.status, escape_display(item.path)]
    if item.added is None and item.removed is None:
        if item.note is None:
            parts.append("?")
    else:
        if item.added:
            parts.append(f"+{item.added}")
        if item.removed:
            parts.append(f"\u2212{item.removed}")
    if item.note is not None:
        parts.append(f"({item.note})")
    return " ".join(parts)


def _cut(text: str, limit: int, note: str) -> str:
    if len(text) <= limit:
        return text
    return text[: max(0, limit - len(note) - 1)].rstrip() + "\n" + note if limit > len(note) else text[: max(0, limit)]


def render_job(outcome: _Outcome, share: int) -> str:
    """One job's block, at most `share` characters: status line, report under its header, the file list."""
    wt = outcome.worktree
    ident = wt.id if wt is not None else "-"
    head = f"[job {outcome.index} {ident} {outcome.status}] {escape_display(outcome.description)}"
    if wt is not None:
        head += f"\ncopy: {wt.folder}"
    rows = [format_item(i) for i in outcome.items[:MAX_FILES_LISTED]]
    if len(outcome.items) > MAX_FILES_LISTED:
        rows.append(f"and {len(outcome.items) - MAX_FILES_LISTED} more files")
    if rows:  # the names come from the child: they sit under an untrusted line, and the total is in the heading
        count = len(outcome.items)
        heading = f"changes ({count} file{'' if count == 1 else 's'}):\n{FILES_HEADER}"
        files = f"{heading}\n" + "\n".join(rows)
    else:
        files = "changes:\n" + (outcome.diff_error or "no files changed")
    files = _cut(files, max(share // 3, 40), "[file list cut]")
    report = f"{outcome.header}\n{outcome.report}" if outcome.report else ""
    room = share - len(head) - len(files) - 2
    report = _cut(report, max(room, 0), "[report cut]") if report else ""
    return "\n".join(part for part in (head, report, files) if part)[:share]


def render_apply(offered: list[tuple[int, str]], report: ApplyReport, not_listed: int = 0) -> str:
    """The user's choice as the model reads it, at most `APPLY_RESERVE` characters: which jobs went in, which were
    skipped, and the files that were not applied with the reason (at most `MAX_SKIPS_LISTED`)."""
    applied = [f"job {n} ({i})" for n, i in offered if n in report.applied]
    skipped = [f"job {n} ({i})" for n, i in offered if n not in report.applied]
    head = f"apply: applied: {', '.join(applied) or 'none'}"
    if skipped:
        head += f"; skipped: {', '.join(skipped)}"
    lines = [head]
    if count := sum(len(paths) for paths in report.applied.values()):
        lines.append(f"files applied: {count}")
    if report.skipped:
        shown = [f"{escape_display(path)[:100]} ({escape(reason)})" for _, path, reason in report.skipped[:MAX_SKIPS_LISTED]]
        more = len(report.skipped) - len(shown)
        lines.append("not applied: " + ", ".join(shown) + (f", and {more} more" if more > 0 else ""))
    if not_listed:
        lines.append(f"{not_listed} file{'' if not_listed == 1 else 's'} not listed (ignored or over 10 MB)")
    return _cut("\n".join(lines), APPLY_RESERVE, "[apply text cut]")


def render(outcomes: list[_Outcome]) -> str:
    share = (TOOL_OUTPUT_LIMIT - APPLY_RESERVE) // max(1, len(outcomes)) - 2
    return "\n\n".join(render_job(o, share) for o in outcomes)


class TasksTool(Tool):
    name: ClassVar[str] = "tasks"
    description: ClassVar[str] = (
        "Run 1-8 independent jobs at once, each by its own coding subagent (read, glob, grep, write, edit, bash) in a "
        "private copy of the workspace as it is now. `jobs` is a list of {description, prompt, agent?}; a prompt must "
        "say exactly what to do and what to report. Each copy leaves out ignored files (node_modules, .venv), "
        "protected files such as .env, and files over 10 MB, so tests that need them may not run there. bash is not "
        "sandboxed and can reach outside the copy. Nothing is applied by the call itself: the answer lists, per job, "
        "its report and the files it changed, then the user is asked which jobs to apply to the workspace and the "
        "answer says what was applied and what was skipped (a file edited in the workspace since, or changed by two "
        "chosen jobs, is a conflict and is skipped). A custom agent without a `tools:` list is read-only (read, glob, "
        "grep); web_fetch, web_search and skill in its list are not offered here and are dropped. A subagent sees only "
        "the AGENTS.md of the launch folder's copy, not one above it at the repository root."
    )
    parameters: ClassVar[dict[str, Any]] = {
        "type": "object",
        "properties": {
            "jobs": {
                "type": "array",
                "description": "1-8 jobs",
                "items": {
                    "type": "object",
                    "properties": {
                        "description": {"type": "string", "description": "3-6 words, shown to the user"},
                        "prompt": {"type": "string", "description": "Full instructions for the subagent"},
                        "agent": {"type": "string", "description": "Name of an agent from 'Available agents'"},
                    },
                    "required": ["description", "prompt"],
                },
            }
        },
        "required": ["jobs"],
    }
    needs_approval: ClassVar[bool] = False
    mutating: ClassVar[bool] = True
    uncancellable: ClassVar[bool | None] = False  # Esc stops the children at once (their bash groups are killed)

    def __init__(
        self, parent: Agent, store: WorktreeStore, max_parallel: int, max_steps: int, agents: Agents | None = None
    ) -> None:
        self._parent = parent
        self._store = store
        self._max_parallel = max_parallel
        self._max_steps = max_steps
        self._agents = agents if agents is not None else Agents.empty()

    @property
    def max_parallel(self) -> int:
        return self._max_parallel

    def label(self, args: dict[str, Any]) -> str:
        jobs = args.get("jobs")
        return f"tasks {len(jobs)} jobs" if isinstance(jobs, list) else "tasks"

    async def prepare(self, args: dict[str, Any], ctx: ToolContext) -> Prepared | ToolResult:
        jobs = args.get("jobs")
        if not isinstance(jobs, list) or not 1 <= len(jobs) <= MAX_JOBS:
            return ToolResult(f"tasks: jobs must be a list of 1-{MAX_JOBS} items", True, "invalid arguments")
        specs: list[tuple[str, str, AgentDef | None]] = []
        for number, job in enumerate(jobs, 1):
            if not isinstance(job, dict):
                return ToolResult(f"tasks: job {number} must be an object", True, "invalid arguments")
            description, prompt, name = job.get("description"), job.get("prompt"), job.get("agent")
            short = " ".join(description.split())[:MAX_DESCRIPTION].rstrip() if isinstance(description, str) else ""
            if not short:
                return ToolResult(f"tasks: job {number} has no description", True, "invalid arguments")
            if not isinstance(prompt, str) or not prompt.strip():
                return ToolResult(f"tasks: job {number} has an empty prompt", True, "invalid arguments")
            if name is not None and not isinstance(name, str):
                return ToolResult(f"tasks: job {number} agent must be a string", True, "invalid arguments")
            defn: AgentDef | None = None
            if name not in (None, "", "default"):
                defn = self._agents.get(name)
                if defn is None:
                    available = ", ".join(self._agents.names()) or "none"
                    return ToolResult(
                        f"tasks: unknown agent '{escape(str(name))}' in job {number} (available: {available})",
                        True,
                        "unknown agent",
                    )
            specs.append((short, prompt, defn))
        progress = ctx.progress

        async def execute() -> ToolResult:
            self._store.begin_call()  # no copy is discarded (`/tasks discard`) while the children work or apply runs
            try:
                return await self._run(specs, progress)
            finally:
                self._store.end_call()

        return Prepared(None, execute)

    async def _run(self, specs: list[tuple[str, str, AgentDef | None]], progress: Any) -> ToolResult:
        try:
            base = await self._store.base()
        except WorktreeError as exc:
            return ToolResult(f"tasks failed: {exc}", True, "error")
        approver = SerialApprover(self._parent.approver)  # one dialog at a time for every job of this call
        gate = asyncio.Semaphore(self._max_parallel)
        outcomes = [_Outcome(n, description) for n, (description, _, _) in enumerate(specs, 1)]

        def tick() -> None:
            """The status line: jobs running now of all, and how many ended."""
            if progress is None:
                return
            running = sum(o.status == "running" for o in outcomes)
            done = sum(o.finished for o in outcomes)
            progress(ToolProgress(f"tasks {running}/{len(outcomes)} running" + (f" \u00b7 {done} done" if done else "")))

        async def job(outcome: _Outcome, prompt: str, defn: AgentDef | None) -> None:
            async with gate:
                try:
                    await self._job(outcome, base, prompt, defn, approver, progress, tick)
                except asyncio.CancelledError:
                    raise
                except Exception as exc:  # one broken job never takes the others down
                    outcome.status = f"failed: {type(exc).__name__}: {escape(str(exc))[:200]}"
                outcome.finished = True
                tick()

        workers = [asyncio.create_task(job(o, p, d)) for o, (_, p, d) in zip(outcomes, specs, strict=True)]
        try:
            await asyncio.gather(*workers)
        except asyncio.CancelledError:
            for worker in workers:
                worker.cancel()
            await asyncio.gather(*workers, return_exceptions=True)  # their bash groups are killed on the way out
            self._mark_cancelled(outcomes)
            if progress is not None:
                summary = ", ".join(f"job {o.index} {o.status}" for o in outcomes)
                progress(Notice("warn", f"tasks cancelled: {summary}; copies kept"))
            raise
        failed = sum(o.status.startswith("failed") for o in outcomes)
        text = render(outcomes)
        if note := await self._apply(outcomes):
            text = f"{text}\n\n{note}"
        done = sum(o.status == "done" for o in outcomes)
        return ToolResult(text, failed == len(outcomes), f"{done}/{len(outcomes)} jobs done")

    async def _apply(self, outcomes: list[_Outcome]) -> str:
        """Ask the user which jobs that changed files to apply and apply them (one undo unit with the turn: the
        parent's checkpoints and file log see the writes). Returns the text for the model, "" when nothing was offered."""
        offered = [
            (o, o.worktree, o.end)
            for o in outcomes
            if o.worktree is not None and o.end and o.items and o.status != "cancelled"
        ]
        if not offered:
            return ""
        parent = self._parent
        if parent.mode is Mode.PLAN:
            return "not applied: plan mode"
        choose = getattr(parent.approver, "choose_apply", None)
        if choose is None:
            return "not applied: this client cannot ask which jobs to apply"
        request = ApplyRequest(
            tuple(
                ApplyJob(o.index, wt.id, o.description, o.status, tuple(format_item(i) for i in o.items))
                for o, wt, _ in offered
            )
        )
        try:
            decision = await choose(request)
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            return f"not applied: could not ask the user ({type(exc).__name__})"
        listed = [(o.index, wt.id) for o, wt, _ in offered]
        chosen = [ChosenJob(o.index, wt, end) for o, wt, end in offered if wt.id in decision.chosen]
        if chosen and parent.mode is Mode.PLAN:  # Tab while the dialog was open
            return "not applied: plan mode"
        ctx = parent.ctx
        not_listed = sum(self._store.skipped_large(c.wt) or 0 for c in chosen)  # before an applied copy is removed
        try:
            report = await apply_jobs(self._store, chosen, ctx.workspace, guard_of(ctx).paths.is_protected, ctx.journal)
        except WorktreeError as exc:
            return f"not applied: {exc}"
        return render_apply(listed, report, not_listed)

    def _mark_cancelled(self, outcomes: list[_Outcome]) -> None:
        for outcome in outcomes:
            if outcome.status == "running":
                outcome.status = "cancelled"
            if outcome.status == "cancelled" and outcome.worktree is not None:
                self._store.write_meta(outcome.worktree, "cancelled")

    def _pool(self, defn: AgentDef | None) -> list[Tool]:
        """Fresh instances of the child's tools; a custom agent's `tools:` list narrows them."""
        every: dict[str, Tool] = {
            "read": ReadTool(), "glob": GlobTool(), "grep": GrepTool(),
            "write": WriteTool(), "edit": EditTool(), "bash": BashTool(),
        }  # fmt: skip
        if defn is None:
            return list(every.values())
        names = DEFAULT_TOOLS if defn.tools is None else defn.tools
        return [every[name] for name in names if name in every]

    async def _job(
        self,
        outcome: _Outcome,
        base: str,
        prompt: str,
        defn: AgentDef | None,
        approver: SerialApprover,
        progress: Any,
        tick: Callable[[], None],
    ) -> None:
        from engine.loop import Agent  # the loop imports this module

        parent = self._parent
        outcome.header = REPORT_HEADER if defn is None else AGENT_REPORT_HEADER.format(name=defn.name)
        try:
            wt = await self._store.create(base, outcome.description, outcome.index)
        except WorktreeError as exc:
            outcome.status = f"failed: {exc}"
            return
        outcome.worktree = wt
        outcome.status = "running"
        tick()
        provider = parent.provider
        pin = getattr(provider, "pinned", None)
        if defn is not None and defn.resolved_model and defn.resolved_model != provider.model and pin is not None:
            provider = pin(defn.resolved_model)
        role = ROLE if defn is None else f"{defn.prompt}\n\n{ROLE}"
        child = Agent(
            provider,
            self._pool(defn),
            approver,
            dataclasses.replace(
                parent.ctx,
                workspace=wt.folder,
                journal=None,
                progress=None,
                # The copy has no .git: without a ceiling git would find a repository above the data folder.
                env_extra={"GIT_CEILING_DIRECTORIES": str(self._store.root.resolve())},
            ),
            self._max_steps,
            today=parent.today,
            recorder=None,
            compact_at=parent.compact_at,
            compact_keep_turns=parent.compact_keep_turns,
            instructions_share=parent.instructions_share,
            instruction_sources=parent.instruction_sources,  # project entries resolve against the child's own worktree
            role="task",
            vision=parent.vision,
            rules=parent.rules,
            watch=parent.watch,
            hooks=parent.hooks,
            subagent=defn.name if defn is not None else f"tasks:job {outcome.index}",  # the hooks' `agent` field
            subagent_label=f"job {outcome.index}: {outcome.description}",  # the approval dialog names the job
            role_prompt=role,
            mode_source=lambda: parent.mode,
            confine=wt.folder,
        )
        child.grants = parent.grants
        state = _ChildState(self._max_steps)

        def sink(event: AgentEvent) -> None:
            state.feed(event)
            if progress is not None and not isinstance(event, (AssistantText, TurnEnded)):
                progress(label_event(outcome.index, event))

        final = "failed"  # what meta.json says when nothing below says better (an unexpected exception)
        end: str | None = None
        try:
            await child.run_turn(prompt, sink)
            state.finish()
            outcome.status = state.status_text()
            outcome.report = state.report()
            try:
                end = await self._store.end(wt)
                outcome.end = end
                outcome.items = tuple(await self._store.diff(wt, end))
            except WorktreeError as exc:
                outcome.diff_error = f"changes unavailable: {exc}"
            final = {"done": "done", "cancelled": "cancelled"}.get(outcome.status, "failed")
        except asyncio.CancelledError:
            outcome.status = final = "cancelled"
            raise
        finally:
            self._store.write_meta(wt, final, end)  # every way out, so no copy stays "running"


class _ChildState:
    """What a child's events add up to: its status and its last text."""

    def __init__(self, max_steps: int) -> None:
        self.max_steps = max_steps
        self.ended = "done"
        self.failure = ""
        self.buffer = ""
        self.last_step_text = ""
        self.last_text = ""

    def _end_step(self) -> None:
        self.last_step_text, self.buffer = self.buffer.strip(), ""
        self.last_text = self.last_step_text or self.last_text

    def feed(self, event: AgentEvent) -> None:
        match event:
            case TurnEnded(ended):
                self.ended = ended
            case Notice("error", text):
                self.failure = text
            case AssistantText(delta):
                self.buffer += delta
            case UsageUpdate(_, _, estimated=False):
                self._end_step()

    def finish(self) -> None:
        if self.buffer:
            self._end_step()

    def status_text(self) -> str:
        if self.ended == "error":
            return f"failed: {escape(self.failure or 'the subagent stopped with an error')[:200]}"
        if self.ended == "step_limit":
            return "step limit"
        if self.ended == "interrupted":
            return "cancelled"
        return "done"

    def report(self) -> str:
        if self.ended == "step_limit":
            note = f"[step limit ({self.max_steps}) reached before the subagent finished]"
            return f"{self.last_text}\n{note}" if self.last_text else note
        if self.ended == "error":
            return ""
        return self.last_step_text or NO_REPORT
