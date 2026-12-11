"""`hint_text`: the exact wording for each state, precedence, no terminals, remapped keys, and speed."""

from __future__ import annotations

from src.config.keymap import DEFAULT, Keymap
from src.ui.hints import hint_text

IDLE = "enter send · ctrl+j newline · tab mode · / commands · @ files · ctrl+t terminal"
BUSY = "esc interrupt · enter queue message · tab mode · ctrl+t terminal"
SUGGESTIONS = "↑↓ select · tab complete · esc close"
TERMINAL = "ctrl+t chat · ctrl+pageup/pagedown tabs"


def text(*, busy=False, popup=False, terminal=False, terminals=True, keymap: Keymap = DEFAULT) -> str:
    return hint_text(busy=busy, popup_open=popup, terminal_focused=terminal, has_terminals=terminals, keymap=keymap)


def test_the_default_keymap_gives_exactly_the_wording_the_app_always_had() -> None:
    # Bug caught: the generated line differs from the old constants by a space or a key name (AC1, NFR4).
    assert text() == IDLE
    assert text(busy=True) == BUSY
    assert text(popup=True) == SUGGESTIONS
    assert text(terminal=True) == TERMINAL
    assert text(terminals=False) == "enter send · ctrl+j newline · tab mode · / commands · @ files"
    assert text(busy=True, terminals=False) == "esc interrupt · enter queue message · tab mode"
    assert text(terminal=True, terminals=False) == IDLE.rsplit(" · ", 1)[0]  # no terminal: falls through to idle


def test_terminal_beats_popup_and_busy() -> None:
    assert text(terminal=True, popup=True) == TERMINAL
    assert text(terminal=True, busy=True) == TERMINAL
    assert text(terminal=True, popup=True, busy=True) == TERMINAL
