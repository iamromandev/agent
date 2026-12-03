# ruff: noqa: RUF001
"""The transcript's look: markers, gutters, spacing, and that replay draws what live entries draw."""

from __future__ import annotations

import asyncio

import pytest
from core.engine.tools.base import ToolResult
from rich.style import Style
from rich.text import Text
from src.tui.widgets.transcript import AssistantEntry, GutterMark, Transcript, UserEntry
from textual.app import App, ComposeResult
from textual.pilot import Pilot
from textual.widget import Widget
from textual.widgets import Static
from textual.widgets._collapsible import CollapsibleTitle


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


def style_at(widget: Widget, row: int, col: int) -> Style:
    strip = _strips(widget)[widget.region.y + row]
    x, pos = widget.region.x + col, 0
    for seg in strip:
        if pos <= x < pos + seg.cell_length:
            return seg.style or Style()
        pos += seg.cell_length
    raise AssertionError("outside the strip")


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






async def test_every_row_of_a_streamed_and_a_finished_reply_sits_at_column_2() -> None:
    async with at() as pilot:
        t = pilot.app.query_one(Transcript)
        await t.write_assistant("first para\n\nsecond para")
        await settle(pilot)
        for _ in range(2):
            (entry,) = pilot.app.query(AssistantEntry)
            out = rows(entry)
            assert out[0].startswith("● first para")
            body = [r for r in out if r.strip()]
            assert len(body) == 2 and all(r.startswith("  ") for r in body[1:])
            await t.end_assistant()
            await settle(pilot)






async def test_a_tool_row_is_one_row_with_a_dim_running_mark_then_the_outcome() -> None:
    async with at() as pilot:
        t = pilot.app.query_one(Transcript)
        entry = await t.add_tool("c1", "read a.py")
        await settle(pilot)
        assert rows(entry) == ["  ⋯ read a.py"]
        assert style_at(entry, 0, 2).color != style_at(entry, 0, 4).color  # dim mark, normal tool name
        assert style_at(entry, 0, 4).bold
        await entry.finish(ToolResult("x", summary="120 lines"), None, False)
        await settle(pilot)
        assert rows(entry) == ["  ✓ read a.py · 120 lines"]
        assert entry.region.height == 1
        assert not any(c in rows(entry)[0] for c in "▶▼─")






async def test_a_bash_result_opens_and_folds_on_click_and_on_enter() -> None:
    async with at() as pilot:
        t = pilot.app.query_one(Transcript)
        entry = await t.add_tool("c1", "bash ls")
        await entry.finish(ToolResult("out1\nout2", summary="exit 0"), None, False)
        await settle(pilot)
        assert entry.collapsed and len(rows(entry)) == 1
        title = entry.query_one(CollapsibleTitle)
        await pilot.click(title)
        await settle(pilot)
        assert not entry.collapsed
        out = rows(entry)
        assert out[1:] == ["    │ out1", "    │ out2"]
        await pilot.click(title)
        await settle(pilot)
        assert entry.collapsed
        title.focus()
        await pilot.press("enter")
        await settle(pilot)
        assert not entry.collapsed
        await pilot.press("enter")
        await settle(pilot)
        assert entry.collapsed






async def test_markup_in_every_kind_is_drawn_literally() -> None:
    raw = "[bold]x[/] [$var]"
    async with at() as pilot:
        t = pilot.app.query_one(Transcript)
        await t.add_user(raw)
        entry = await t.add_tool("c1", f"read {raw}")
        await entry.finish(ToolResult("x", summary=raw), None, False)
        await t.add_notice("info", raw)
        await settle(pilot)
        out = shown(pilot.app)
        assert out[0] == f"› {raw}"
        assert out[1] == f"  ✓ read {raw} · {raw}"
        assert out[2] == f"  ℹ {raw}"






class Marked(GutterMark, Static):
    DEFAULT_CSS = "Marked { padding: 0 0 0 2; height: auto; }"
    gutter_mark = Text("● ")


class MarkHost(App[None]):
    def compose(self) -> ComposeResult:
        yield Marked("hello world " * 10, id="m")
        yield Static("\n".join(str(i) for i in range(60)))


async def test_the_gutter_mark_is_skipped_when_the_widget_is_too_narrow() -> None:
    async with MarkHost().run_test(size=(10, 30)) as pilot:
        await settle(pilot)
        assert rows(pilot.app.query_one(Marked))[0].startswith("● hello")
    async with MarkHost().run_test(size=(1, 30)) as pilot:
        await settle(pilot)
        assert "●" not in "".join(rows(pilot.app.query_one(Marked)))




TAILS = {
    "bullet list": ["Steps:\n\n- one\n", "- two\n", "- three"],
    "ordered list": ["Steps:\n\n1. one\n", "2. two\n", "3. three"],
    "table": ["T:\n\n| a | b |\n|---|---|\n", "| 1 | 2 |\n", "| 3 | 4 |"],
    "blockquote": ["Q:\n\n> one\n", "> two\n", "> three"],
}




@pytest.mark.parametrize("tail", list(TAILS))
async def test_only_the_last_block_of_a_streaming_reply_is_newest(tail: str) -> None:
    async with at() as pilot:
        t = pilot.app.query_one(Transcript)
        for delta in TAILS[tail]:
            await t.write_assistant(delta)
            await pilot.pause()
            (entry,) = pilot.app.query(AssistantEntry)
            flags = [c.has_class("newest") for c in entry.children]
            assert flags == [False] * (len(flags) - 1) + [True]


