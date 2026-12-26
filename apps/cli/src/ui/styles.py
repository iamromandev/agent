"""Every style of the TUI, and helpers that build styled `Text` from plain strings.

Text from the model, files, commands or the user is only ever appended as plain text: it is never
parsed as markup. Colors are ANSI names, so they follow the terminal palette in light and dark themes.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass
from functools import lru_cache
from typing import Literal

from rich.cells import cell_len, set_cell_size
from rich.color import Color
from rich.style import Style
from rich.syntax import Syntax
from rich.text import Text
from textual.color import Color as TextualColor
from textual.theme import Theme

Level = Literal["info", "warn", "error"]
Outcome = Literal["ok", "error", "ended", "replayed"] | None


@dataclass(frozen=True)
class Palette:
    """The colours the transcript, `/diff` and `/usage` draw with: ANSI names until a theme is chosen."""

    accent: Style
    ok: Style
    error: Style
    modified: Style
    type_changed: Style
    notice: Mapping[Level, Style]


TOOL_NAME = Style(bold=True)
DIM = Style(dim=True)
PLAIN = Style()
ANSI = Palette(
    accent=Style(color="cyan"),
    ok=Style(color="green"),
    error=Style(color="red"),
    modified=Style(color="yellow"),  # /diff: the status letters and the added/removed lines reuse ok and error
    type_changed=Style(color="magenta"),
    notice={"info": Style(dim=True), "warn": Style(color="yellow"), "error": Style(color="red", bold=True)},
)
# Aliases of ANSI for importers that do not follow the theme; drawing code reads `palette()` instead.
ACCENT, OK, ERROR, MODIFIED, TYPE_CHANGED, NOTICE = ANSI.accent, ANSI.ok, ANSI.error, ANSI.modified, ANSI.type_changed, ANSI.notice
ICONS = {"info": "ℹ", "warn": "⚠", "error": "✗"}  # noqa: RUF001 - the info sign is the intended glyph
MARK_OK, MARK_ERROR, MARK_ENDED = "✓", "✗", "⏹"
MARK_RUNNING = "⋯"
MARK_REPLAYED = "·"  # a replayed call: the session does not keep its outcome
MARK_USER = "› "  # noqa: RUF001 - the prompt marker is the intended glyph

_current = ANSI


def palette() -> Palette:
    return _current


def set_palette(p: Palette) -> None:
    global _current
    _current = p


def _style(colour: str, *, bold: bool = False) -> Style:
    return Style(color=TextualColor.parse(colour).hex6, bold=bold or None)


def palette_of(theme: Theme) -> Palette:
    """The roles' colours from the theme's generated colour system, so a theme that leaves out `success`, `error`,
    `warning`, `secondary` or `accent` gets Textual's derived ones."""
    derived = theme.to_color_system().generate()

    def c(role: str) -> str:  # the theme's own colour as written (generate() rounds it), else the derived one
        return getattr(theme, role, None) or derived[role]

    return Palette(
        accent=_style(c("accent")),
        ok=_style(c("success")),
        error=_style(c("error")),
        modified=_style(c("warning")),
        type_changed=_style(c("secondary")),
        notice={"info": Style(dim=True), "warn": _style(c("warning")), "error": _style(c("error"), bold=True)},
    )


def _marks() -> dict[str, tuple[str, Style]]:
    p = palette()
    return {"ok": (MARK_OK, p.ok), "error": (MARK_ERROR, p.error), "ended": (MARK_ENDED, DIM), "replayed": (MARK_REPLAYED, DIM)}


def tool_title(label: str, summary: str, outcome: Outcome) -> Text:
    """`mark name argument · summary`; a dim `⋯` while the call runs (outcome None)."""
    text = Text()
    if outcome is None:
        text.append(MARK_RUNNING, DIM)
        text.append(" ")
    else:
        mark, style = _marks()[outcome]
        text.append(mark, style)
        text.append(" ")
    name, space, rest = label.partition(" ")
    text.append(name, TOOL_NAME)
    if space:
        text.append(" ")
        text.append(rest, palette().accent)
    if summary:
        text.append(" · ", DIM)
        text.append(summary, DIM)
    return text


def notice_text(level: Level, text: str, icon: str | None = None) -> Text:
    return Text(f"{icon or ICONS[level]} {text}", style=palette().notice[level])


def session_row(title: str, when: str, count: int, title_width: int) -> Text:
    one_line = " ".join(title.split("\n")).replace("\r", "")
    shown = one_line if cell_len(one_line) <= title_width else set_cell_size(one_line, title_width - 1) + "…"
    row = Text(shown + " " * (title_width - cell_len(shown)) + "  ")
    row.append(when, DIM)
    row.append(f"  {count:>3}")
    return row


_CRLF = re.compile(r"\r+((?:\x1b\[[0-9;:]*m)*)\n")
_COLON = re.compile(r"\x1b\[[0-9;]*[34]8:[0-9;:]*m")
_COLOR = re.compile(r"([34]8):(?:2:(?:\d*:)?(\d*):(\d*):(\d*)|5:(\d*))")


def _semicolons(match: re.Match[str]) -> str:
    def color(m: re.Match[str]) -> str:
        kind, r, g, b, n = m.groups()
        return f"{kind};5;{n}" if n is not None else f"{kind};2;{r};{g};{b}"

    return _COLOR.sub(color, match.group())


def ansi_output(display: str) -> Text:
    """Command output with its colors as styles (`Text.from_ansi` never reads markup).

    A `\\r` before a newline is dropped first (CRLF, also with colors in between), as Rich would blank
    the line. Colon-form colors (`38:2::r:g:b`, `48:5:n`), which Rich ignores, become semicolon form.
    Rich keeps only the last `\\r` segment of a line (a progress bar redrawn in place shows its final
    state), while the model's copy keeps every segment.
    """
    return Text.from_ansi(_COLON.sub(_semicolons, _CRLF.sub(r"\1\n", display)))


def diff_theme(dark: bool) -> str:
    return "ansi_dark" if dark else "ansi_light"


def diff_text(body: str, dark: bool) -> Text:
    """A highlighted diff as `Text`: Textual cannot take a selection from a `Syntax`, so `ctrl+c` would quit."""
    code = body.expandtabs(4)
    text = Syntax("", "diff", theme=diff_theme(dark), word_wrap=True).highlight(code)
    if not code.endswith("\n"):
        text.remove_suffix("\n")  # the lexer's own: it would draw as a blank row
    return text


_PYTE_NAMES = {"brown": "yellow"}  # pyte's name for ANSI yellow; its other names are those of Rich's palette


@lru_cache(maxsize=1024)  # bounded: a program can print any of 16 million colors
def terminal_color(name: str) -> Color | None:
    """A color of a terminal screen (pyte: an ANSI name, `brightX`, `rrggbb`, or `default`); None is the terminal's own."""
    if name == "default":
        return None
    if name.startswith("bright"):
        base = name.removeprefix("bright")
        return Color.parse(f"bright_{_PYTE_NAMES.get(base, base)}")
    if len(name) == 6 and all(c in "0123456789abcdef" for c in name):
        return Color.parse(f"#{name}")
    return Color.parse(_PYTE_NAMES.get(name, name))


@lru_cache(maxsize=4096)
def terminal_style(
    fg: str, bg: str, bold: bool, italics: bool, underscore: bool, strikethrough: bool, reverse: bool
) -> Style:
    """The style of one cell of a terminal screen; cached, as screens repeat a few styles many times."""
    return Style(
        color=terminal_color(fg),
        bgcolor=terminal_color(bg),
        bold=bold or None,
        italic=italics or None,
        underline=underscore or None,
        strike=strikethrough or None,
        reverse=reverse or None,
    )
