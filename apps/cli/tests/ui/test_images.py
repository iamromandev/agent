"""Images attached with `@path` in the app: vision at send time, notices, the session, /undo."""

from __future__ import annotations

import asyncio
from pathlib import Path

from engine.testing.fakes import FakeCatalog
from sdk.provider import Done, TextDelta

from src.ui.widgets.chat_input import ChatInput
from src.ui.widgets.transcript import NoticeEntry
from tests.ui.conftest import AppFactory, settled, type_and_send, until

PNG = b"\x89PNG\r\n\x1a\n" + b"\0" * 2048
REPLY = [TextDelta("ok"), Done(1, 1)]


def _notices(app) -> list[str]:
    return [e.text[2:] for e in app.query(NoticeEntry)]  # without the level mark


# pasted images (ctrl+v)


import pytest  # noqa: E402
from engine.client import clipboard  # noqa: E402

from src.ui.widgets.attachment_panel import AttachmentPanel  # noqa: E402

VISION_CAT = FakeCatalog(["fake"], capabilities={"fake": ("vision",)})


@pytest.fixture
def clip(monkeypatch: pytest.MonkeyPatch):
    """The clipboard: `state["next"]` is an image (bytes), None (text only), or an exception to raise."""
    state: dict = {"next": PNG, "calls": 0}

    async def read(dest_dir: Path, timeout: float = 2.0):
        state["calls"] += 1
        number = state["calls"]
        await asyncio.sleep(state.get("delay", 0))
        item = state["next"]
        if isinstance(item, Exception):
            raise item
        if item is None:
            return None
        path = dest_dir / f"{number}.png"
        path.write_bytes(item)
        return path

    monkeypatch.setattr(clipboard, "read_clipboard_image", read)
    return state


def _chips(app) -> str:
    return app.query_one(AttachmentPanel).plain


async def _paste(pilot, app, count: int = 1) -> None:
    for i in range(count):
        await pilot.press("ctrl+v")
        await until(pilot, lambda want=i + 1: _chips(app).count("[image") >= want)


async def test_a_pasted_image_over_the_limit_is_refused(make_app: AppFactory, clip) -> None:
    app = make_app([REPLY], context_window=20_000, catalog=VISION_CAT)
    async with app.run_test() as pilot:
        await _paste(pilot, app, 10)
        await pilot.press("ctrl+v")
        await until(pilot, lambda: "not attached clipboard (image limit (10 per message))" in _notices(app))
        assert _chips(app).count("[image") == 10


async def test_a_message_that_never_sends_keeps_the_chips(
    make_app: AppFactory, clip, monkeypatch: pytest.MonkeyPatch
) -> None:
    app = make_app([REPLY], context_window=20_000, catalog=VISION_CAT)
    async with app.run_test() as pilot:
        await _paste(pilot, app)
        monkeypatch.setattr(app.agent, "prompt_hooks", _block)
        await type_and_send(pilot, "hi")
        await settled(app)
        assert "[image 1" in _chips(app)
        assert app.query_one(ChatInput).text == "hi"


async def _block(text, emit):
    from engine.hooks.setup import HookDecision

    return HookDecision(True, "no", [], [])


async def test_a_pasted_image_is_sent_with_a_plain_notice(make_app: AppFactory, clip) -> None:
    app = make_app([REPLY], context_window=20_000, catalog=VISION_CAT)
    async with app.run_test() as pilot:
        await _paste(pilot, app)
        await type_and_send(pilot, "what is this")
        await until(pilot, lambda: any(n.startswith("image clipboard (PNG, ") for n in _notices(app)))
        await settled(app)
        assert [len(m.images) for m in app.agent.history if m.role == "user"] == [1]
