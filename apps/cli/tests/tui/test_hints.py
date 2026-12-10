"""`hint_text`: the exact wording for each state, precedence, no terminals, remapped keys, and speed."""

from __future__ import annotations

import itertools
import time

from cli.tui.hints import hint_text
from cli.tui.keymap import DEFAULT, Keymap, build_keymap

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


def test_remapped_keys_show_in_every_state_that_names_them() -> None:
    # Bug caught: a hint still shows the default key after a remap (AC13, R15).
    km = build_keymap(
        {"terminal.prev_tab": ["ctrl+left"], "terminal.next_tab": ["ctrl+right"], "app.interrupt": ["ctrl+g"], "app.mode": ["f3"]},
        {"app.terminal": ["f2"]},
    )
    assert text(terminal=True, keymap=km) == "ctrl+t/f2 chat · ctrl+left/ctrl+right tabs"
    assert text(busy=True, keymap=km) == "ctrl+g interrupt · enter queue message · f3 mode · ctrl+t/f2 terminal"
    assert text(popup=True, keymap=km) == "↑↓ select · f3 complete · ctrl+g close"  # the keys the open list takes
    assert text(keymap=km).startswith("enter send · ctrl+j newline · f3 mode")


def test_an_action_with_no_key_drops_its_hint() -> None:
    km = build_keymap({"input.newline": [], "terminal.prev_tab": [], "terminal.next_tab": ["ctrl+right"]}, None)
    assert text(keymap=km) == "enter send · tab mode · / commands · @ files · ctrl+t terminal"
    assert text(terminal=True, keymap=km) == "ctrl+t chat · ctrl+right tabs"
    km = build_keymap({"terminal.prev_tab": [], "terminal.next_tab": []}, None)
    assert text(terminal=True, keymap=km) == "ctrl+t chat"


def test_ten_thousand_calls_take_under_a_second() -> None:
    combos = list(itertools.product([False, True], repeat=4))
    start = time.perf_counter()
    for i in range(10_000):
        b, p, t, h = combos[i % 16]
        hint_text(busy=b, popup_open=p, terminal_focused=t, has_terminals=h)
    assert time.perf_counter() - start < 1.0
