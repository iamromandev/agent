"""The `workflows` plugin: the `/workflow` command. Recipes of model steps and tool calls run as one operation of the
host (`sdk.operations`): one plan dialog, then each call through the main agent's tools under every normal check."""

from __future__ import annotations

from collections.abc import Awaitable, Callable, Mapping, Sequence
from datetime import datetime
from pathlib import Path

from sdk.operations import Operation
from sdk.plugins import CommandHost, PluginCommand, PluginContext, TrustItems, TrustNeeds
from sdk.text import escape, escape_display, visible
from sdk.tools.base import Tool

from workflows_plugin.recipes.loader import Workflows, global_names, load_workflows
from workflows_plugin.recipes.model import RunResult
from workflows_plugin.runs.index import RunIndex
from workflows_plugin.runs.runner import WorkflowRunner, report
from workflows_plugin.runs.timings import TimingStore

WORKFLOW_USAGE = "usage: /workflow [list | run <name> [input] | resume [id] [--redo <step>] | cancel]"
WORKFLOW_RUNNING = "a workflow is running (Esc or /workflow cancel stops it)"
PLAN_MODE = "workflows need build or edits mode — press Tab to switch"
HELD = "global config held until trusted"


def parse_resume(args: list[str]) -> tuple[str | None, str | None] | None:
    """`(run id, redo step)` of `resume [id] [--redo <step>]` (the flag before or after the id), None when malformed."""
    run_id: str | None = None
    redo: str | None = None
    i = 0
    while i < len(args):
        word = args[i]
        if word == "--redo":
            if redo is not None or i + 1 >= len(args) or args[i + 1].startswith("--"):
                return None
            redo = args[i + 1]
            i += 2
        elif word.startswith("--") or run_id is not None:
            return None
        else:
            run_id = word
            i += 1
    return run_id, redo


class WorkflowsPlugin:
    name = "workflows"

    def __init__(
        self,
        *,
        workflows: Workflows | None = None,
        index: RunIndex | None = None,
        timings: TimingStore | None = None,
        now: Callable[[], datetime] | None = None,
    ) -> None:
        # The arguments are for tests: recipes that are not read from the folders, and run and timing stores that are
        # not the machine's own, and a fixed clock. The real plugin has none of them.
        self.workflows = workflows if workflows is not None else Workflows()
        self._preset = workflows is not None
        self._index = index
        self._timings = timings
        self._now = now
        self.root: Path | None = None

    def tool_types(self) -> Sequence[type[Tool]]:
        return ()

    def trust_needs(
        self, global_data: Mapping[str, object] | None, project_data: Mapping[str, object] | None, workspace: Path
    ) -> TrustNeeds | None:
        """The global workflows the launch marker holds back (project recipes run nothing by themselves: no project items,
        so a project's trust hash is what it was without this plugin)."""
        names = global_names()
        if not names:
            return None
        items = TrustItems(
            tuple(f"workflow {visible(name)}" for name in names), ("workflow", "workflows"), "workflows", next_launch=True
        )
        return TrustNeeds(None, items)

    def tools(self, ctx: PluginContext) -> Sequence[Tool]:
        self.root = ctx.root
        if not self._preset:
            hold = not ctx.global_active()
            self.workflows = load_workflows(ctx.root, hold_global=hold)
            for warning in self.workflows.warnings:
                ctx.warn(warning)
            held = self.workflows.held
            if held:
                n = len(held)
                ctx.warn(
                    f"{HELD}: {n} global workflow{'s' * (n != 1)} not loaded; "
                    f"{'they return' if n != 1 else 'it returns'} at the next launch after you trust it"
                )
        return []

    def commands(self) -> Sequence[PluginCommand]:
        return (PluginCommand("workflow", "run a workflow (list, run, resume, cancel)", self._run),)

    # /workflow

    def _listing(self) -> str:
        lines = [
            f"{escape(w.name)} ({w.source}): {escape_display(' '.join(w.description.split()))}"
            + (f" — input: {escape_display(' '.join(w.input_help.split()))}" if w.input_help else "")
            for _, w in sorted(self.workflows.items.items())
        ]
        lines.extend(self.workflows.warnings)
        return "\n".join(lines) if lines else "No workflows."

    def _runner(self) -> WorkflowRunner:
        if self._index is None:
            self._index = RunIndex.for_workspace(self.root if self.root is not None else Path.cwd())
        if self._timings is None:
            self._timings = TimingStore.default()
        if self._now is None:
            return WorkflowRunner(self._index, timings=self._timings)
        return WorkflowRunner(self._index, now=self._now, timings=self._timings)

    async def _run(self, rest: str, host: CommandHost) -> None:
        """`/workflow` lists; `run <name> <input>` and `resume [id]` start an operation; `cancel` stops it."""
        words = rest.split(maxsplit=2)
        sub = words[0] if words else ""
        if not words or (sub == "list" and len(words) == 1):
            await host.notice("info", self._listing())
            return
        if sub == "cancel" and len(words) == 1:
            cancel = getattr(host, "cancel_operation", None)
            if cancel is None or not cancel():
                await host.notice("info", "no workflow is running")
            return
        resume = parse_resume(rest.split()[1:]) if sub == "resume" else None
        valid = (sub == "run" and len(words) in (2, 3)) or resume is not None
        if not valid:
            await host.notice("warn", WORKFLOW_USAGE)
            return
        start = getattr(host, "start_operation", None)
        if start is None:
            await host.notice("warn", "workflows are not available here")
            return
        if not host.workflow_active():
            refusal = getattr(host, "refusal", None)
            if refusal is not None and (reason := refusal("/workflow")) is not None:
                await host.notice("warn", reason)
                return
            plan_mode = getattr(host, "plan_mode", None)
            if plan_mode is not None and plan_mode():
                await host.notice("warn", PLAN_MODE)
                return
        # the busy lines (a running operation, a plugin's `busy()`) come before the name lookup, as `start_operation` would say them
        probe = getattr(host, "operation_refusal", None)
        if probe is not None and (reason := probe(label="workflow", busy=WORKFLOW_RUNNING)) is not None:
            await host.notice("warn", reason)
            return
        runner = self._runner()
        if sub == "run":
            wf = self.workflows.items.get(words[1])
            if wf is None:
                await host.notice("warn", f"no workflow named '{escape_display(words[1])}' (/workflow lists them)")
                return
            text = words[2] if len(words) == 3 else ""

            def action(op: Operation) -> Awaitable[RunResult]:
                return runner.run(wf, text, op)
        else:
            assert resume is not None
            run_id, redo = resume

            def action(op: Operation) -> Awaitable[RunResult]:
                return runner.resume(self.workflows.items.get, run_id, op, redo)

        async def job(op: Operation) -> None:
            await report(runner, op, lambda: action(op))

        reason = start(job, label="workflow", busy=WORKFLOW_RUNNING)
        if reason is not None:
            await host.notice("warn", reason)


def plugin() -> WorkflowsPlugin:
    return WorkflowsPlugin()
