"""generate_image in the app: the input stays usable during a slow run and Esc stops it within a second (AC13, NFR4)."""

from __future__ import annotations

import os
from pathlib import Path

import pytest
from engine.events import TaskProgress
from sdk.events import ToolProgress
from sdk.provider import Done, TextDelta, ToolCall, ToolCallEvent

from src.ui.widgets.status import StatusBar
from src.ui.widgets.transcript import Transcript
from tests.ui.conftest import AppFactory, ImagePluginFactory, choose, dialog, type_and_send, until

pytest.importorskip("image.main")  # the image extra (Apple Silicon only); the fixture loads the plugin by name


def _gone(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return True
    return False


async def test_the_status_bar_shows_progress_while_running_and_clears_after(
    make_app: AppFactory, image_plugins: ImagePluginFactory, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("image.clients.mflux.PROGRESS_TICK", 0.05)
    monkeypatch.setenv("FAKE_MFLUX_MODE", "progress")
    monkeypatch.setenv("FAKE_MFLUX_DELAY", "0.15")
    monkeypatch.setenv("HF_HUB_CACHE", str(tmp_path / "hub"))
    workspace = tmp_path / "ws"
    workspace.mkdir()
    call = ToolCallEvent(ToolCall("c1", "generate_image", {"prompt": "p", "path": "a.png", "width": 256, "height": 256, "steps": 6}))
    app = make_app([[call, Done(1, 1)], [TextDelta("ok"), Done(1, 1)]], workspace=workspace, plugins=image_plugins(edit=False, upscale=False, workspace=workspace), context_window=4000)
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
