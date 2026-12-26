"""`hint_text`: the exact wording for each state, precedence, no terminals, remapped keys, the help, and speed."""

from __future__ import annotations

from src.config.keymap import DEFAULT, Keymap, build_keymap
from src.ui.app import help_text
from src.ui.hints import hint_text

IDLE = "enter send · ctrl+j newline · tab mode · ctrl+f find · / commands · @ files · ctrl+t terminal"
BUSY = "esc interrupt · enter add to turn · ctrl+n queue · tab mode · ctrl+t terminal"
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
    assert text(terminals=False) == "enter send · ctrl+j newline · tab mode · ctrl+f find · / commands · @ files"
    assert text(busy=True, terminals=False) == "esc interrupt · enter add to turn · ctrl+n queue · tab mode"
    assert text(terminal=True, terminals=False) == IDLE.replace(" · ctrl+t terminal", "")  # falls through to idle


def test_terminal_beats_popup_and_busy() -> None:
    assert text(terminal=True, popup=True) == TERMINAL
    assert text(terminal=True, busy=True) == TERMINAL
    assert text(terminal=True, popup=True, busy=True) == TERMINAL


def test_the_find_and_new_below_entries_and_the_help_follow_changed_keys() -> None:
    # Bug caught: a hint or the help goes on naming the default key (AC17).
    keys = {"chat.find": ["f6"], "chat.bottom": ["f7"], "chat.copy_found": ["f8"], "chat.page_up": ["f9"], "input.queue": ["f11"]}
    keymap = build_keymap({**keys, "chat.page_down": ["f10"]}, None)
    assert " · f6 find · " in text(keymap=keymap)
    assert hint_text(busy=True, popup_open=False, terminal_focused=False, has_terminals=False, below=True, keymap=keymap).startswith(
        "↓ new below · f7 · esc interrupt"
    )
    finding = hint_text(busy=False, popup_open=False, terminal_focused=False, has_terminals=False, finding=True, keymap=keymap)
    assert finding == "↑↓ older/newer · enter stay · esc back · f8 copy"
    shown = help_text(keymap)
    for part in ("f9 / f10 scroll the conversation", "f7 go to the newest", "f6 find", "f8 copy", "/copy copy the last reply", "/queue <text> or f11"):
        assert part in shown, part
    assert "ctrl+c copy the selected text" in help_text(DEFAULT)
