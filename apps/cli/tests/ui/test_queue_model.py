"""The queue panel's lines (no app); the queue itself is tested in `packages/py/engine/tests/host/test_queue.py`."""

from __future__ import annotations

from engine.host.queue import Queued

from src.ui.queue import panel_lines


def _q(text: str) -> Queued:
    return Queued(text, text, None)


def test_panel_lines_show_five_then_the_count() -> None:
    lines = panel_lines([_q(str(n)) for n in range(7)])
    assert lines == [f"{n}" for n in range(5)] + ["and 2 more"]


def test_panel_lines_escape_control_and_bidi_characters() -> None:
    (line,) = panel_lines([_q("a\x1b[2Jb‮c")])
    assert "\x1b" not in line and "‮" not in line
    assert line.startswith("a")
