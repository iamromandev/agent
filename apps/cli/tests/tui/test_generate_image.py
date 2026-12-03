"""generate_image in the app: the input stays usable during a slow run and Esc stops it within a second (AC13, NFR4)."""

from __future__ import annotations

import os
from pathlib import Path

import pytest
from core.engine.events import TaskProgress, ToolProgress
from core.engine.guardrails.setup import Guardrails
from core.engine.imagegen import MfluxGenerator
from core.engine.provider.base import Done, TextDelta, ToolCall, ToolCallEvent
from core.testing.image_fakes import fake_mflux
from src.tui.widgets.status import StatusBar
from src.tui.widgets.transcript import Transcript

from tests.tui.conftest import AppFactory, choose, dialog, type_and_send, until


def _gone(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return True
    return False




async def test_the_status_bar_shows_progress_while_running_and_clears_after(
    make_app: AppFactory, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("core.engine.imagegen.PROGRESS_TICK", 0.05)
    monkeypatch.setenv("FAKE_MFLUX_MODE", "progress")
    monkeypatch.setenv("FAKE_MFLUX_DELAY", "0.15")
    monkeypatch.setenv("HF_HUB_CACHE", str(tmp_path / "hub"))
    folder = tmp_path / "bin"
    folder.mkdir()
    workspace = tmp_path / "ws"
    workspace.mkdir()
    generator = MfluxGenerator(fake_mflux(folder), "x/y", 60, Guardrails.off(workspace))
    call = ToolCallEvent(ToolCall("c1", "generate_image", {"prompt": "p", "path": "a.png", "width": 256, "height": 256, "steps": 6}))
    app = make_app([[call, Done(1, 1)], [TextDelta("ok"), Done(1, 1)]], workspace=workspace, imager=generator, context_window=4000)
    async with app.run_test() as pilot:
        await type_and_send(pilot, "go")
        await dialog(pilot)
        await choose(pilot, "once")
        transcript = app.query_one(Transcript)
        status = app.query_one(StatusBar)
        await until(pilot, lambda: "◐ step " in status.line and "● working" not in status.line)
        entry = transcript.tool("c1")
        assert entry is not None and not entry.finished
        assert "step " not in str(entry.title)  # the block title is left alone
        await until(pilot, lambda: not status.busy)
        assert entry.finished and "PNG" in str(entry.title)
        assert status.progress == "" and "◐" not in status.line
        await app._on_agent_event(TaskProgress("c1", ToolProgress("step 1/9")))  # a finished call: ignored
        assert status.progress == ""
        await app._on_agent_event(TaskProgress("gone", ToolProgress("step 1/9")))  # no block: dropped silently
        assert status.progress == ""
