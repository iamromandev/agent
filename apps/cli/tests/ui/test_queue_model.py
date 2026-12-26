"""The queue panel's lines (no app); the queue itself is tested in `packages/py/engine/tests/host/test_queue.py`."""

from __future__ import annotations

from engine.host.queue import Queued

from src.ui.queue import panel_lines


def _q(text: str) -> Queued:
    return Queued(text, text, None)


def test_panel_lines_show_five_then_the_count() -> None:
    lines = panel_lines([_q(str(n)) for n in range(7)])
    assert lines == [f"{n}" for n in range(5)] + ["and 2 more"]
    held = [f"later {n}" for n in range(4)]  # after the waiting ones, marked, within the same five lines
    marked = [f"after this turn: later {n}" for n in range(3)]
    assert panel_lines([_q("0"), _q("1")], held) == ["0", "1", *marked, "and 1 more"]


def test_panel_lines_escape_control_and_bidi_characters() -> None:
    text = "a\x1b[2Jb‮c"
    for line, start in zip(panel_lines([_q(text)], [text]), ("a", "after this turn: a"), strict=True):
        assert "\x1b" not in line and "‮" not in line
        assert line.startswith(start)
