from __future__ import annotations

import pytest
from src.tui.widgets.chat_input import PROMPT, ChatInput, InputRow
from textual.color import Color
from textual.widget import Widget

from tests.tui.conftest import AppFactory

BOX_CHARS = "│╭╮╰╯┌┐└┘▔▁▎▊"


def _rows(widget: Widget) -> list[str]:
    """The screen rows the widget covers, children included, as the compositor draws them."""
    strips = widget.screen._compositor.render_strips()
    box = widget.region  # includes the border
    return [strips[y].text[box.x : box.right] for y in range(box.y, box.bottom)]


def _fg_at(widget: Widget, row: int, col: int) -> Color:
    """The foreground colour of the cell at (row, col) inside the widget, as rendered."""
    strip = widget.screen._compositor.render_strips()[widget.region.y + row]
    x = widget.region.x + col
    pos = 0
    for seg in strip:
        if pos <= x < pos + seg.cell_length:
            assert seg.style is not None and seg.style.color is not None
            return Color.from_rich_color(seg.style.color)
        pos += seg.cell_length
    raise AssertionError("cell outside the strip")


def _luminance(color: Color) -> float:
    return color.brightness


@pytest.mark.parametrize("width", [40])
async def test_lines_above_and_below_fill_the_width_without_a_box(make_app: AppFactory, width: int) -> None:
    app = make_app()
    async with app.run_test(size=(width, 24)) as pilot:
        await pilot.pause()
        rows = _rows(app.query_one("#input-row", InputRow))

    assert rows[0] == "─" * width
    assert rows[-1] == "─" * width
    assert not any(c in row for row in rows for c in BOX_CHARS)


async def test_lines_are_accent_with_focus_and_panel_without(make_app: AppFactory) -> None:
    app = make_app()
    async with app.run_test(size=(80, 24)) as pilot:
        await pilot.pause()
        row = app.query_one("#input-row", InputRow)
        css = app.get_css_variables()
        accent, panel = Color.parse(css["accent"]), Color.parse(css["panel"])
        assert row.styles.border_top[1] == accent
        assert row.styles.border_bottom[1] == accent

        app.set_focus(app.query_one("#transcript"))
        await pilot.pause()
        assert row.styles.border_top[1] == panel
        assert row.styles.border_bottom[1] == panel

        app.query_one(ChatInput).focus()
        await pilot.pause()
        assert row.styles.border_top[1] == accent






async def test_second_line_starts_under_the_text_without_a_marker(make_app: AppFactory) -> None:
    app = make_app()
    async with app.run_test(size=(80, 24)) as pilot:
        chat = app.query_one(ChatInput)
        chat.text = "a\nb"
        await pilot.pause()
        rows = _rows(app.query_one("#input-row", InputRow))
        prompt = app.query_one("#prompt")

        assert rows[1][2] == "a"
        assert rows[2][:2] == "  "
        assert rows[2][2] == "b"
        assert PROMPT.strip() not in rows[2]
        assert prompt.region.right == chat.region.x






async def test_input_is_still_found_by_id_inside_its_row(make_app: AppFactory) -> None:
    app = make_app()
    async with app.run_test(size=(80, 24)) as pilot:
        await pilot.pause()
        assert isinstance(app.query_one("#input", ChatInput), ChatInput)
        assert isinstance(app.query_one("#input-row"), InputRow)


