"""The wording of the key-hints line under the input, built from the keymap in effect. Pure: no Textual, no IO.

An entry names an action, and its keys are the ones that action has now, so a hint never shows a key that does
something else. An action with no key leaves its entry out."""

from __future__ import annotations

from dataclasses import dataclass

from src.config.keymap import DEFAULT, Keymap

MIN_ROWS = 20  # the line hides below this window height
SEP = " · "
TABS = "tabs"  # the entry that joins `terminal.prev_tab` and `terminal.next_tab`


@dataclass(frozen=True)
class Entry:
    action: str | None  # the action whose keys lead the entry; None: `keys` is fixed text
    keys: str
    label: str


IDLE = (
    Entry(None, "enter", "send"),
    Entry("input.newline", "", "newline"),
    Entry("app.mode", "", "mode"),
    Entry("chat.find", "", "find"),
    Entry(None, "/", "commands"),
    Entry(None, "@", "files"),
    Entry("app.terminal", "", "terminal"),
)
BUSY = (
    Entry("app.interrupt", "", "interrupt"),
    Entry(None, "enter", "add to turn"),
    Entry("input.queue", "", "queue"),
    Entry("app.mode", "", "mode"),
    Entry("app.terminal", "", "terminal"),
)
SUGGESTIONS = (  # the keys an open list takes are the mode and interrupt keys
    Entry(None, "↑↓", "select"),
    Entry("app.mode", "", "complete"),
    Entry("app.interrupt", "", "close"),
)
FIND = (  # the bar's own keys are fixed
    Entry(None, "↑↓", "older/newer"),
    Entry(None, "enter", "stay"),
    Entry(None, "esc", "back"),
    Entry("chat.copy_found", "", "copy"),
)
TERMINAL = (Entry("app.terminal", "", "chat"), Entry(TABS, "", TABS))


def _shown(key: str) -> str:
    return "esc" if key == "escape" else key


def _tabs(keymap: Keymap) -> str:
    prev, next_ = keymap.keys_for("terminal.prev_tab"), keymap.keys_for("terminal.next_tab")
    if prev == ("ctrl+pageup",) and next_ == ("ctrl+pagedown",):
        return "ctrl+pageup/pagedown"  # a pair that shares its modifier is written once
    return "/".join(_shown(k) for k in (*prev, *next_))


def _render(entry: Entry, keymap: Keymap) -> str | None:
    if entry.action is None:
        return f"{entry.keys} {entry.label}"
    if entry.action == TABS:
        keys = _tabs(keymap)
    else:
        found = keymap.keys_for(entry.action)
        # Two keys write a new line (ctrl+j and shift+enter): one is enough on a short line.
        keys = "/".join(_shown(k) for k in (found[:1] if entry.action == "input.newline" else found))
    return f"{keys} {entry.label}" if keys else None


def hint_text(
    *,
    busy: bool,
    popup_open: bool,
    terminal_focused: bool,
    has_terminals: bool,
    keymap: Keymap = DEFAULT,
    below: bool = False,
    finding: bool = False,
) -> str:
    """Precedence: terminal focused, find bar focused, suggestion list open, busy, idle. Without terminals the terminal entries are
    left out and a focused terminal (impossible then) falls through to the next state."""
    if terminal_focused and has_terminals:
        entries = TERMINAL
    elif finding:
        entries = FIND
    elif popup_open:
        entries = SUGGESTIONS
    else:
        entries = BUSY if busy else IDLE
    terminal = entries is TERMINAL
    if not has_terminals:
        entries = tuple(e for e in entries if e.action != "app.terminal")
    shown = [text for e in entries if (text := _render(e, keymap)) is not None]
    if below and not terminal:
        keys = "/".join(_shown(k) for k in keymap.keys_for("chat.bottom"))
        shown.insert(0, f"↓ new below · {keys}" if keys else "↓ new below")
    return SEP.join(shown)
