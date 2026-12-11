from __future__ import annotations

import pytest
from engine.host.queue import Queued
from engine.todo import TodoItem
from textual.color import Color
from textual.widget import Widget

from cli.tui.widgets.attachment_panel import AttachmentPanel
from cli.tui.widgets.queue_panel import QueuePanel
from cli.tui.widgets.todo_panel import TodoPanel
from tests.tui.conftest import AppFactory

SIZES = [40, 80]
CHIP = "clipboard (PNG, 214 KB)"


def _rows(widget: Widget) -> list[str]:
    strips = widget.screen._compositor.render_strips()
    box = widget.region
    return [strips[y].text[box.x : box.right] for y in range(box.y, box.bottom)]


def _todos(done: int, total: int) -> list[TodoItem]:
    return [TodoItem(f"item {n}", "done" if n < done else "pending") for n in range(total)]


def _q(text: str) -> Queued:
    return Queued(text, text, None)


def _check_top(rows: list[str], label: str, width: int) -> None:
    prefix = f"─ {label} "
    assert rows[0].startswith(prefix)
    assert rows[0] == prefix + "─" * (width - len(prefix))
    assert not any("│" in r for r in rows)


@pytest.mark.parametrize("width", SIZES[:1])
async def test_todo_panel_top_row_has_label_and_fills_the_width(make_app: AppFactory, width: int) -> None:
    app = make_app()
    async with app.run_test(size=(width, 24)) as pilot:
        panel = app.query_one(TodoPanel)
        panel.show(_todos(2, 5))
        await pilot.pause()
        rows = _rows(panel)
    _check_top(rows, "todos 2/5", width)
    assert len(rows) == 6  # top line plus five items, no bottom border


async def test_every_panel_top_line_is_the_panel_colour(make_app: AppFactory) -> None:
    app = make_app()
    async with app.run_test(size=(80, 24)) as pilot:
        todo, queue, images = app.query_one(TodoPanel), app.query_one(QueuePanel), app.query_one(AttachmentPanel)
        todo.show(_todos(0, 2))
        queue.show([_q("x")])
        images.show([CHIP])
        await pilot.pause()
        panel_color = Color.parse(app.get_css_variables()["panel"])
        for panel in (todo, queue, images):
            assert panel.styles.border_top[1] == panel_color, type(panel).__name__
            assert panel.styles.border_top[0] == "solid"
            assert panel.styles.border_bottom[0] == ""
