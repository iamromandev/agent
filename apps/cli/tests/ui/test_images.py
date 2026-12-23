"""Images attached with `@path` in the app: vision at send time, notices, the session, /undo."""

from __future__ import annotations

import asyncio
from pathlib import Path

from engine.host import session
from engine.testing.fakes import FakeCatalog, Gate
from sdk.provider import Done, TextDelta, ToolCall, ToolCallEvent

from src.ui.widgets.chat_input import ChatInput
from src.ui.widgets.transcript import NoticeEntry
from tests.ui.conftest import AppFactory, reached, settled, type_and_send, until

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


@pytest.mark.parametrize("sent", ["alone", "another while the hook runs", "another during the reply", "two blocked"])
async def test_an_image_pasted_for_a_message_sent_mid_turn_goes_with_it_or_comes_back(
    make_app: AppFactory, clip, monkeypatch: pytest.MonkeyPatch, sent: str
) -> None:
    # Bug caught: the image of a blocked message goes to the model with the next one, is dropped (the turn's outcome
    # says "delivered" for its first message), or the first message's image comes back with it.
    from engine.hooks.setup import HookDecision

    first, second, third, hook = Gate(), Gate(), Gate(), Gate()

    async def block_bad(text: str, emit) -> HookDecision:
        if text == "bad":
            hook.reached.set()
            await hook.release.wait()
        return HookDecision("bad" in text, "no", [], [])

    def images() -> list[int]:
        return [len(m.images) for m in app.agent.history if m.role == "user"]

    read = ToolCallEvent(ToolCall("c1", "read", {"path": "a.txt"}))
    script = [[read, first, Done(1, 1)], [second, *REPLY], [third, *REPLY]]
    app = make_app(script, context_window=50_000, catalog=VISION_CAT)
    async with app.run_test() as pilot:
        monkeypatch.setattr(app.agent, "prompt_hooks", block_bad)
        await _paste(pilot, app)
        await type_and_send(pilot, "go")
        await reached(first)
        await _paste(pilot, app)
        await type_and_send(pilot, "good" if sent == "alone" else "bad")
        first.release.set()
        if sent != "alone":
            await reached(hook)
            if sent == "another while the hook runs":
                await type_and_send(pilot, "innocent")
            hook.release.set()
        await reached(second)
        await pilot.pause()
        assert _chips(app) == ""
        if sent == "alone":
            second.release.set()
            await settled(app)
            assert images() == [1, 1] and _chips(app) == "" and app.query_one(ChatInput).text == ""
            return

        if sent == "another during the reply":
            await type_and_send(pilot, "next")
        elif sent == "two blocked":  # the next turn ends before it is under way, with an image of its own
            await _paste(pilot, app)
            await type_and_send(pilot, "also bad")
        second.release.set()
        if sent != "two blocked":
            await reached(third)
            assert _chips(app).count("[image") == 1  # with its text: the next turn has taken its own images
            third.release.set()
        await settled(app)
        await pilot.pause()

        assert images() == ([1] if sent == "two blocked" else [1, 0])
        assert [path.name for path, _, _ in app._pending] == (["2.png", "3.png"] if sent == "two blocked" else ["2.png"])
        assert _chips(app).count("[image") == len(app._pending) and "bad" in app.query_one(ChatInput).text


async def test_an_image_already_delivered_does_not_come_back_when_a_later_message_fails(
    make_app: AppFactory, clip, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Bug caught: giving back "the turn's images" for a message that failed before it took any: those of the first one.
    gate = Gate()
    expand = session.expand_mentions

    def broken(text: str, *args):
        if text == "fine":
            raise RuntimeError("disk gone")
        return expand(text, *args)

    monkeypatch.setattr(session, "expand_mentions", broken)
    read = ToolCallEvent(ToolCall("c1", "read", {"path": "a.txt"}))
    app = make_app([[read, gate, Done(1, 1)], REPLY], context_window=50_000, catalog=VISION_CAT)
    async with app.run_test() as pilot:
        await _paste(pilot, app)
        await type_and_send(pilot, "go")
        await reached(gate)
        await type_and_send(pilot, "fine")
        gate.release.set()
        await settled(app)
        await pilot.pause()

        assert any("disk gone" in n for n in _notices(app)) and app.query_one(ChatInput).text == "fine"
        assert [len(m.images) for m in app.agent.history if m.role == "user"] == [1] and _chips(app) == ""
