from __future__ import annotations

import pytest
from textual.widget import Widget

from cli.tui.widgets.chat_input import PROMPT, ChatInput, InputRow
from tests.tui.conftest import AppFactory

BOX_CHARS = "│╭╮╰╯┌┐└┘▔▁▎▊"


def _rows(widget: Widget) -> list[str]:
    """The screen rows the widget covers, children included, as the compositor draws them."""
    strips = widget.screen._compositor.render_strips()
    box = widget.region  # includes the border
    return [strips[y].text[box.x : box.right] for y in range(box.y, box.bottom)]


@pytest.mark.parametrize("width", [40])
async def test_lines_above_and_below_fill_the_width_without_a_box(make_app: AppFactory, width: int) -> None:
    app = make_app()
    async with app.run_test(size=(width, 24)) as pilot:
        await pilot.pause()
        rows = _rows(app.query_one("#input-row", InputRow))

    assert rows[0] == "─" * width
    assert rows[-1] == "─" * width
    assert not any(c in row for row in rows for c in BOX_CHARS)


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
