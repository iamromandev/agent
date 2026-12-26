# ruff: noqa: RUF001
"""The transcript's look: markers, gutters, spacing, and that replay draws what live entries draw."""

from __future__ import annotations

import asyncio

import pytest
from rich.syntax import Syntax
from rich.text import Text
from textual.app import App, ComposeResult
from textual.pilot import Pilot
from textual.widget import Widget
from textual.widgets import Static

from src.ui.styles import diff_text
from src.ui.widgets.transcript import AssistantEntry, GutterMark, Transcript, UserEntry


class Host(App[None]):
    def compose(self) -> ComposeResult:
        yield Transcript(id="t")


def _strips(widget: Widget):
    return widget.screen._compositor.render_strips()


def rows(widget: Widget) -> list[str]:
    """Screen rows the widget covers, right-trimmed."""
    box = widget.region
    strips = _strips(widget)
    return [strips[y].text[box.x : box.right].rstrip() for y in range(box.y, box.bottom)]


def shown(app: App[None]) -> list[str]:
    """The transcript's rows without the empty tail below its content."""
    out = rows(app.query_one(Transcript))
    while out and not out[-1]:
        out.pop()
    return out


async def settle(pilot: Pilot) -> None:
    """Until the screen has drawn the same rows twice in a row: two fixed pauses are not enough on a loaded machine."""
    await pilot.pause()
    if not pilot.app.query(Transcript):
        await pilot.pause()
        return
    last = None
    for _ in range(100):
        await pilot.pause()
        now = shown(pilot.app)
        if now == last and now:
            return
        last = now
        await asyncio.sleep(0.02)


def at(width: int = 80):
    return Host().run_test(size=(width, 40))


async def test_a_user_message_is_marked_and_wraps_under_its_text() -> None:
    async with at() as pilot:
        t = pilot.app.query_one(Transcript)
        await t.add_user("fix it")
        await t.add_user("a\nb")
        await settle(pilot)
        first, second = pilot.app.query(UserEntry)
        assert rows(first) == ["› fix it"]
        assert rows(second) == ["› a", "  b"]
        assert first.styles.background.a == 0


class Marked(GutterMark, Static):
    DEFAULT_CSS = "Marked { padding: 0 0 0 2; height: auto; }"
    gutter_mark = Text("● ")


TAILS = {
    "bullet list": ["Steps:\n\n- one\n", "- two\n", "- three"],
    "table": ["T:\n\n| a | b |\n|---|---|\n", "| 1 | 2 |\n", "| 3 | 4 |"],
    "blockquote": ["Q:\n\n> one\n", "> two\n", "> three"],
}


@pytest.mark.parametrize("tail", ["table"])
async def test_only_the_last_block_of_a_streaming_reply_is_newest(tail: str) -> None:
    async with at() as pilot:
        t = pilot.app.query_one(Transcript)
        for delta in TAILS[tail]:
            await t.write_assistant(delta)
            await pilot.pause()
            (entry,) = pilot.app.query(AssistantEntry)
            flags = [c.has_class("newest") for c in entry.children]
            assert flags == [False] * (len(flags) - 1) + [True]


async def test_a_diff_takes_as_many_rows_as_rich_drew_for_it() -> None:
    # Bug caught: `diff_text` adds a blank row to a body without a final newline, or drops one of several.
    bodies = ["", "+a\n-b", "+a\n-b\n", "+a\n-b\n\n\n"]

    class Both(App[None]):
        def compose(self) -> ComposeResult:
            for body in bodies:
                yield Static(Syntax(body, "diff", theme="ansi_dark", word_wrap=True))
                yield Static(diff_text(body, True))

    app = Both()
    async with app.run_test(size=(80, 40)):
        heights = [widget.size.height for widget in app.query(Static)]
        assert heights[1::2] == heights[0::2]
