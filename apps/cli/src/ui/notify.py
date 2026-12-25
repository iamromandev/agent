"""What tells the user that the agent needs them: a desktop notification where the terminal is known to support it, else
the bell. Only the fixed phrases below ever reach the terminal."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Literal

Attention = Literal["approval", "question", "choice", "trust", "done", "failed"]

PHRASES: Mapping[Attention, str] = {
    "approval": "agent: approval needed",
    "question": "agent: question waiting",
    "choice": "agent: choice needed",
    "trust": "agent: trust prompt",
    "done": "agent: finished",
    "failed": "agent: turn failed",
}
BELL = "\a"
PROGRAMS = frozenset({"iTerm.app", "ghostty", "WezTerm"})  # TERM_PROGRAM
TERMS = frozenset({"xterm-kitty", "xterm-ghostty"})  # TERM


def sequence(kind: Attention, mode: bool | Literal["bell"], env: Mapping[str, str]) -> str:
    """What to write to the terminal for `kind` under the `tui.notify` setting `mode`. Inside tmux or screen the real
    terminal cannot be known: the bell."""
    if mode is False:
        return ""
    term = env.get("TERM", "")
    known = env.get("TERM_PROGRAM") in PROGRAMS or term in TERMS
    if mode == "bell" or not known or env.get("TMUX") or term.startswith(("tmux", "screen")):
        return BELL
    return f"\x1b]9;{PHRASES[kind]}\x1b\\"
