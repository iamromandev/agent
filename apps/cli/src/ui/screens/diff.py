"""The viewer of the last turn's changes and of the uncommitted ones: a file list and the coloured unified diff of the
selected file. One key switches between the two; uncommitted changes are read again on every switch to them.

Read-only and fail-safe: Escape or `q` dismisses it, nothing is written to the transcript or the session. Every string
shown comes from the workspace, so it is a `rich.text.Text` built from `escape_display`ed pieces, never markup."""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable
from typing import ClassVar

from engine.turn_diff import BANNER, NO_FILES, ChangeSet, DiffItem, FileDiff, LineKind, TurnDiff, render_lines
from engine.uncommitted import NotAvailable, Uncommitted
from rich.style import Style
from rich.text import Text
from sdk.text import escape, escape_display
from textual import on
from textual.app import ComposeResult
from textual.binding import Binding, BindingType
from textual.containers import Horizontal, VerticalScroll
from textual.css.query import NoMatches
from textual.screen import Screen
from textual.widgets import Label, OptionList, Static
from textual.widgets.option_list import Option

from src.config.keymap import DEFAULT, close_label, key_label
from src.ui.styles import DIM, PLAIN, palette

Loader = Callable[[ChangeSet, DiffItem], Awaitable[FileDiff]]
ReadUncommitted = Callable[[], Awaitable[Uncommitted]]


def line_styles() -> dict[LineKind, Style]:
    p = palette()
    return {"add": p.ok, "del": p.error, "hunk": DIM, "meta": DIM, "ctx": PLAIN}


def status_styles() -> dict[str, Style]:
    p = palette()
    return {"A": p.ok, "D": p.error, "M": p.modified, "T": p.type_changed}


MORE_ID = "more"
UNCHECKED_ID = "unchecked"
ALSO_BY_OTHER = "also changed by another session"
MINUS = "\u2212"  # the minus sign, not a hyphen: the counts line up with `+`
LAST_TURN, UNCOMMITTED = "Last turn", "Uncommitted"
NO_TURN = "There is no last turn to show"
NO_CHANGES = "No uncommitted changes"
NO_CHANGES_FOUND = "No changes in the files that were checked"
OFF_LOOP_LINES = 200  # a diff with more lines is turned into text in a thread


def describe(item: DiffItem) -> Text:
    """One list row: status letter, escaped path, the counts that are not zero (`?` when git could not count and
    nothing else says why) and the note."""
    row = Text()
    row.append(item.status, status_styles()[item.status])
    row.append(f" {escape_display(item.path)}")
    counts = []
    if item.added:
        counts.append(f"+{item.added}")
    if item.removed:
        counts.append(f"{MINUS}{item.removed}")
    if item.added is None and item.removed is None and not item.note:
        counts.append("?")
    if counts:
        row.append(f" {' '.join(counts)}", DIM)
    if item.note:
        row.append(f" ({escape_display(item.note)})", DIM)
    if item.foreign:
        row.append(f" ({ALSO_BY_OTHER})", DIM)
    return row


def body(file_diff: FileDiff) -> Text:
    """The diff pane's text."""
    text = Text(no_wrap=False, overflow="fold")
    styles = line_styles()
    for line in render_lines(file_diff):
        text.append(line.text + "\n", styles[line.kind])
    if not text.plain:
        text.append("(no content changes)", DIM)
    return text


def headline(source: str, diff: ChangeSet | None) -> str:
    count = len(diff.items) + diff.more if diff is not None else 0
    return f"{source} · {count} file{'' if count == 1 else 's'}"


class DiffScreen(Screen[None]):
    DEFAULT_CSS = """
    DiffScreen { layout: vertical; }
    DiffScreen #source { height: 1; padding: 0 1; text-style: bold; }
    DiffScreen #banner { height: auto; color: $warning; padding: 0 1; }
    DiffScreen #note { height: 1; color: $warning; padding: 0 1; }
    DiffScreen #hint { height: 1; color: $text-muted; padding: 0 1; }
    DiffScreen Horizontal { height: 1fr; }
    DiffScreen #files { width: 40%; border-right: solid $accent; }
    DiffScreen #pane { width: 60%; padding: 0 1; }
    """
    BINDINGS: ClassVar[list[BindingType]] = [
        Binding("escape", "dismiss", "Close", show=False, id="dialog.close.q"),
        Binding("q", "dismiss", "Close", show=False, id="dialog.close.q"),
        Binding("pageup", "scroll_diff(-1)", "Scroll up", show=False, priority=True, id="viewer.page_up"),
        Binding("pagedown", "scroll_diff(1)", "Scroll down", show=False, priority=True, id="viewer.page_down"),
        Binding("d", "switch_source", "Source", show=False, priority=True, id="viewer.source"),
    ]
    AUTO_FOCUS = "#files"

    def __init__(
        self,
        turn: TurnDiff | None,
        loader: Loader,
        *,
        uncommitted: Uncommitted | None = None,
        read_uncommitted: ReadUncommitted | None = None,
    ) -> None:
        """Opens on `uncommitted` when it is given, else on `turn`. Without `read_uncommitted` (a shared session) there is
        no other source."""
        super().__init__()
        self._turn = turn
        self._loader = loader
        self._read_uncommitted = read_uncommitted
        self._source = LAST_TURN if uncommitted is None else UNCOMMITTED
        self.diff: ChangeSet | None = turn if uncommitted is None else uncommitted
        self._shown = 0  # the list on screen: the rows' ids carry it, so a message of an earlier list is told apart
        self._reading = False  # uncommitted changes are being read; the last turn is on screen meanwhile
        self._request = 0  # the read whose result is wanted

    def compose(self) -> ComposeResult:
        yield Label(Text(headline(self._source, self.diff)), id="source")
        if self._turn is not None and self._turn.fallback:
            yield Label(Text(BANNER), id="banner")
        yield Label(Text(""), id="note")
        with Horizontal():
            yield OptionList(*self._options(), id="files")
            with VerticalScroll(id="pane"):
                yield Static(Text(""), id="diff")
        yield Label(Text(self._hint()), id="hint")

    def _options(self) -> list[Option]:
        if self.diff is None:
            return []
        options = [Option(describe(item), id=f"{self._shown}:{n}") for n, item in enumerate(self.diff.items)]
        if self.diff.more:
            options.append(Option(Text(f"and {self.diff.more} more files", style=DIM), id=MORE_ID, disabled=True))
        if unchecked := self._unchecked():
            text = f"{unchecked} file{'' if unchecked == 1 else 's'} not checked"
            options.append(Option(Text(text, style=DIM), id=UNCHECKED_ID, disabled=True))
        return options

    def _unchecked(self) -> int:
        """The files there was no time to compare: nobody knows whether they changed, so the header leaves them out."""
        return self.diff.unchecked if isinstance(self.diff, Uncommitted) else 0

    def _hint(self) -> str:
        keymap = getattr(self.app, "keymap", DEFAULT)
        scroll = "/".join(key_label(k) for k in (*keymap.keys_for("viewer.page_up"), *keymap.keys_for("viewer.page_down")))
        source = "/".join(key_label(k) for k in keymap.keys_for("viewer.source")) if self._read_uncommitted else ""
        parts = [
            "Up/Down file",
            f"{source} source" if source else "",
            f"{scroll} scroll" if scroll else "",
            "Tab focus",
            f"{close_label(keymap, with_q=True)} close" if keymap.keys_for("dialog.close") else "",
        ]
        return " · ".join(p for p in parts if p)

    def on_mount(self) -> None:
        self.query_one("#pane").can_focus = True
        self._say("")
        self._select_first()

    def _select_first(self) -> None:
        """What goes with a new list: the banner, and the first file's diff or why there is none."""
        for banner in self.query("#banner"):
            banner.display = self._source == LAST_TURN
        if self.diff is not None and self.diff.items:
            self.query_one(OptionList).highlighted = 0
            return
        if self._source == UNCOMMITTED:
            why = NO_CHANGES_FOUND if self._unchecked() else NO_CHANGES
        else:
            why = NO_TURN if self.diff is None else NO_FILES
        self._show(Text(why, style=DIM))

    def _say(self, text: str) -> None:
        """The one-line note under the header; `text` is already safe to show."""
        note = self.query_one("#note", Label)
        note.update(Text(text, no_wrap=True, overflow="ellipsis"))
        note.display = bool(text)

    def _head(self, text: str) -> None:
        self.query_one("#source", Label).update(Text(text))

    # the source

    def _switch_to(self, source: str, diff: ChangeSet | None) -> None:
        self.workers.cancel_group(self, "diff-file")
        self._source, self.diff = source, diff
        self._shown += 1
        self._head(headline(source, diff))
        files = self.query_one(OptionList)
        files.clear_options()
        files.add_options(self._options())
        self._select_first()

    def action_switch_source(self) -> None:
        if self._read_uncommitted is None:
            return
        self._say("")
        if self._reading:
            self._stop_reading()
            self.workers.cancel_group(self, "diff-source")
        elif self._source == UNCOMMITTED:
            self._switch_to(LAST_TURN, self._turn)
        else:
            self._reading = True
            self._request += 1
            self._head(f"{UNCOMMITTED} · loading…")
            self.run_worker(
                self._read(self._read_uncommitted, self._request), group="diff-source", exclusive=True, exit_on_error=False
            )

    def _stop_reading(self) -> None:
        """Back to the last turn, which never left the screen; a result that still comes is not wanted."""
        self._reading = False
        self._request += 1
        self._head(headline(self._source, self.diff))

    async def _read(self, read: ReadUncommitted, request: int) -> None:
        found: Uncommitted | None = None
        try:
            found, why = await read(), ""
        except NotAvailable as error:  # its text is escaped
            why = str(error)
        except Exception as error:  # a turn is running, say: shown in the note, never raised into the app
            why = escape(str(error))[:200]
        if request != self._request or not self.is_attached:
            return
        if found is None:
            self._stop_reading()
            self._say(why)
        else:
            self._reading = False
            self._switch_to(UNCOMMITTED, found)

    # the diff pane

    @on(OptionList.OptionHighlighted)
    def _highlighted(self, event: OptionList.OptionHighlighted) -> None:
        event.stop()
        shown, _, number = (event.option.id or "").partition(":")
        if self.diff is None or shown != str(self._shown):  # the row of a list that was replaced, or the last line
            return
        item = self.diff.items[int(number)]
        self._show(Text("loading…", style=DIM))
        self.run_worker(self._load(self.diff, item), group="diff-file", exclusive=True, exit_on_error=False)

    async def _load(self, diff: ChangeSet, item: DiffItem) -> None:
        try:
            loaded = await self._loader(diff, item)
            # Up to 5,000 lines of up to 2,000 characters: turned into text away from the event loop when it is big.
            content = await asyncio.to_thread(body, loaded) if len(loaded.lines) > OFF_LOOP_LINES else body(loaded)
        except Exception as error:  # git failed, the store is gone: shown in the pane, never raised into the app
            content = Text(f"Could not load this file: {escape(str(error)[:200])}", style=palette().error)
        if diff is self.diff:
            self._show(content)

    def _show(self, content: Text) -> None:
        try:
            self.query_one("#diff", Static).update(content)
        except NoMatches:  # the screen is being removed
            return

    def action_scroll_diff(self, direction: int) -> None:
        pane = self.query_one("#pane", VerticalScroll)
        pane.scroll_page_down() if direction > 0 else pane.scroll_page_up()
