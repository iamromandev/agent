"""`Hooks.run`: which entries run, how a run is read (exit codes, JSON), and what a decision carries. No processes."""

from __future__ import annotations

from pathlib import Path

from core.engine.hooks.config import DEFAULT_TIMEOUT, Event, HookEntry
from core.engine.hooks.runner import HookRun
from core.engine.hooks.setup import Hooks
from core.engine.permissions.rules import Source
from core.testing.fakes import FakeRunner

WORKSPACE = Path("/work/space")


def entry(command: str = "x", event: Event = "PreToolUse", matcher: str | None = None, source: Source = "global") -> HookEntry:
    return HookEntry(event, command, matcher, DEFAULT_TIMEOUT, source)


def make(runner: FakeRunner, *entries: HookEntry, active: bool = True) -> Hooks:
    return Hooks(entries, [], runner, lambda: active, WORKSPACE)
















async def test_a_runner_that_raises_is_a_warning_never_an_exception() -> None:
    def boom(command: str, payload: dict) -> HookRun:
        raise RuntimeError("kaput")

    decision = await make(FakeRunner(boom), entry()).run("PreToolUse", {}, tool="edit")

    [outcome] = decision.outcomes
    assert not decision.blocked and outcome.outcome == "warning" and "kaput" in outcome.text


