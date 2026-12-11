"""edit_image in the app: pasted images become labels, the transcript is unchanged, /undo reverses the edit (AC4, AC8, AC11)."""

from __future__ import annotations

from pathlib import Path

import pytest
from engine.client import clipboard
from engine.loop import PASTED_NOTE
from sdk.provider import Done, TextDelta, ToolCall, ToolCallEvent
from sdk.testing.image_fakes import png

from cli.tui.widgets.attachment_panel import AttachmentPanel
from tests.tui.conftest import AppFactory, ImagePluginFactory, settled, type_and_send, until

pytest.importorskip("image.plugin")  # the image extra (Apple Silicon only); the fixture loads the plugin by name

PASTED = png(40, 30) + b"clip"
CALL = {"prompt": "pencil sketch", "image": "clipboard:1", "path": "sketch.png", "width": 256, "height": 256, "seed": 3}


@pytest.fixture
def clip(monkeypatch: pytest.MonkeyPatch) -> None:
    async def read(dest_dir: Path, timeout: float = 2.0) -> Path:
        path = dest_dir / "1.png"
        path.write_bytes(PASTED)
        return path

    monkeypatch.setattr(clipboard, "read_clipboard_image", read)


def _script(**overrides: object) -> list:
    call = ToolCallEvent(ToolCall("c1", "edit_image", {**CALL, **overrides}))
    return [[call, Done(1, 1)], [TextDelta("ok"), Done(1, 1)]]


async def _paste(pilot, app) -> None:
    await pilot.press("ctrl+v")
    await until(pilot, lambda: "[image 1" in app.query_one(AttachmentPanel).plain)


REPLY = [TextDelta("ok"), Done(1, 1)]
NOTE = PASTED_NOTE.format(tools="edit_image", labels="clipboard:1 (PNG, 40\u00d730)")


def _user_contents(app) -> list[str]:
    return [m.content for m in app.agent.history if m.role == "user"]


async def test_a_merged_queue_turn_labels_the_images_that_turn_took(
    make_app: AppFactory, image_plugins: ImagePluginFactory, clip: None, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from engine.testing.fakes import Gate

    from tests.tui.conftest import reached

    monkeypatch.setenv("HF_HUB_CACHE", str(tmp_path / "hub"))
    workspace = tmp_path / "ws"
    workspace.mkdir()
    gate = Gate()
    app = make_app([[gate], REPLY], workspace=workspace, plugins=image_plugins(generate=False, upscale=False, workspace=workspace), context_window=20_000)
    async with app.run_test() as pilot:
        await type_and_send(pilot, "first")
        await reached(gate)
        await _paste(pilot, app)
        await type_and_send(pilot, "second")
        gate.release.set()
        await settled(app)
        await pilot.pause()
        assert _user_contents(app) == ["first", f"second\n\n{NOTE}"]
