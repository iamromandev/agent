"""The key-hints line under the input: placement, wording per state, width, height and focus."""

from __future__ import annotations

from textual.color import Color
from textual.widget import Widget

from src.ui.widgets.chat_input import InputRow
from src.ui.widgets.key_hints import KeyHints
from src.ui.widgets.status import StatusBar
from tests.ui.conftest import AppFactory, until

IDLE = "enter send · ctrl+j newline · tab mode · ctrl+f find · / commands · @ files · ctrl+t terminal"


def _strip(widget: Widget, y: int):
    return widget.screen._compositor.render_strips()[y]


def _row_text(app, widget: Widget) -> str:
    return _strip(widget, widget.region.y).text[widget.region.x : widget.region.right]


def _hints(app) -> KeyHints:
    return app.query_one(KeyHints)


async def test_the_line_sits_between_the_input_and_the_status_bar_two_columns_in_and_dim(make_app: AppFactory) -> None:
    app = make_app(terminals=True)
    async with app.run_test(size=(100, 24)) as pilot:
        await pilot.pause()
        row, hints, status = app.query_one("#input-row", InputRow), _hints(app), app.query_one(StatusBar)
        assert hints.region.y == row.region.bottom
        assert status.region.y == hints.region.bottom
        line = _strip(hints, hints.region.y)
        assert line.text[: 2 + len("enter send")] == "  enter send"
        assert _row_text(app, hints).strip() == IDLE
        await pilot.resize_terminal(80, 24)
        await pilot.pause()
        assert "ctrl+f find" in _row_text(app, hints)
        await pilot.resize_terminal(100, 24)
        await pilot.pause()

        pos, fg = 0, None
        for seg in line:
            if pos <= 2 < pos + seg.cell_length:
                assert seg.style is not None and seg.style.color is not None
                fg = Color.from_rich_color(seg.style.color)
            pos += seg.cell_length
        assert fg is not None
        assert hints.styles.auto_color and abs(hints.styles.color.a - 0.6) < 0.01  # `$text-muted`: auto 60%
        assert app.get_css_variables()["text-muted"] == "auto 60%"


# --- suggestion lists ----------------------------------------------------------------------------

SUGGESTIONS = "↑↓ select · tab complete · esc close"


async def test_the_command_list_shows_suggestions_and_esc_returns_idle(make_app: AppFactory) -> None:
    app = make_app(terminals=True)
    async with app.run_test() as pilot:
        await pilot.pause()
        await pilot.press("/", "m", "o")
        await until(pilot, lambda: _hints(app).plain == SUGGESTIONS)
        await pilot.press("escape")
        await until(pilot, lambda: _hints(app).plain == IDLE)
