"""The viewer of the last turn's changes and of the uncommitted ones: a file list and the diff of the selected file
(`DiffPane`). One key switches between the two; uncommitted changes are read again on every switch to them.

Read-only and fail-safe: Escape or `q` dismisses it, nothing is written to the transcript or the session. Every string
shown comes from the workspace, so it is a `rich.text.Text` built from `escape_display`ed pieces, never markup."""

from __future__ import annotations

from collections.abc import Awaitable, Callable
from typing import TYPE_CHECKING, ClassVar, cast

from engine.turn_diff import BANNER, NO_FILES, ChangeSet, DiffItem, FileDiff, TurnDiff
from engine.uncommitted import NotAvailable, Uncommitted
from rich.cells import cell_len
from rich.style import Style
from rich.text import Text
from sdk.text import escape, escape_display
from textual import on
from textual.actions import SkipAction
from textual.app import ComposeResult
from textual.binding import Binding, BindingType
from textual.containers import Horizontal
from textual.content import Content
from textual.css.styles import RulesMap
from textual.screen import Screen
from textual.strip import Strip
from textual.style import Style as VisualStyle
from textual.visual import RenderOptions, Visual
from textual.widgets import Label, OptionList
from textual.widgets.option_list import Option

from src.config.keymap import DEFAULT, close_label, key_label
from src.ui.styles import DIM, palette
from src.ui.widgets.diff_pane import SPLIT_WIDTH, DiffPane

if TYPE_CHECKING:
    from src.ui.app import AgentApp

Loader = Callable[[ChangeSet, DiffItem], Awaitable[FileDiff]]
ReadUncommitted = Callable[[], Awaitable[Uncommitted]]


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
TOO_NARROW = f"Side by side needs a {SPLIT_WIDTH}-column diff pane"


def shorten(path: str, room: int) -> str:
    """`path` in at most `room` cells, cut at its start, at a folder when one is left: `…/screens/diff.py`."""
    if cell_len(path) <= room:
        return path
    tail = path[max(0, len(path) - room + 1) :]
    while tail and cell_len(tail) > room - 1:
        tail = tail[1:]
    if "/" in tail:
        tail = tail[tail.index("/") :]
    return f"\u2026{tail}"


def _tail(item: DiffItem) -> list[tuple[str, Style]]:
    """What follows the path in a row: the counts that are not zero (`?` when git could not count and nothing else says
    why) and the notes."""
    counts = []
    if item.added:
        counts.append(f"+{item.added}")
    if item.removed:
        counts.append(f"{MINUS}{item.removed}")
    if item.added is None and item.removed is None and not item.note:
        counts.append("?")
    tail = [(f" {' '.join(counts)}", DIM)] if counts else []
    if item.note:
        tail.append((f" ({escape_display(item.note)})", DIM))
    if item.foreign:
        tail.append((f" ({ALSO_BY_OTHER})", DIM))
    return tail


def describe(item: DiffItem) -> Text:
    """One list row: status letter, escaped path and `_tail`."""
    return _row(item, escape_display(item.path), _tail(item))


def _row(item: DiffItem, path: str, tail: list[tuple[str, Style]]) -> Text:
    row = Text()
    row.append(item.status, status_styles()[item.status])
    row.append(f" {path}")
    for text, style in tail:
        row.append(text, style)
    return row


class FileRow(Visual):
    """A list row that shortens its path to the list's width, so the status and the file name stay visible. As text it
    is the whole row. A `Visual` of one line: the list asks every row for its height, which a Rich renderable would be
    drawn to answer."""

    def __init__(self, item: DiffItem) -> None:
        self._item = item

    def __str__(self) -> str:
        return describe(self._item).plain

    def get_optimal_width(self, rules: RulesMap, container_width: int) -> int:
        return describe(self._item).cell_len

    def get_height(self, rules: RulesMap, width: int) -> int:
        return 1

    def render_strips(self, width: int, height: int | None, style: VisualStyle, options: RenderOptions) -> list[Strip]:
        path, tail = escape_display(self._item.path), _tail(self._item)
        rest = len("M ") + sum(cell_len(text) for text, _ in tail)
        name = cell_len(f"\u2026/{path.rsplit('/', 1)[-1]}")  # kept even when the counts and the note then don't fit
        row = _row(self._item, shorten(path, max(1, width - rest, min(name, width - 2))), tail)
        row.truncate(width, overflow="ellipsis")
        return Content.from_rich_text(row).render_strips(width, height, style, options)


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
    DiffScreen #files { width: 30%; max-width: 40; border-right: solid $accent; }
    """
    BINDINGS: ClassVar[list[BindingType]] = [
        Binding("escape", "dismiss", "Close", show=False, id="dialog.close.q"),
        Binding("q", "dismiss", "Close", show=False, id="dialog.close.q"),
        Binding("pageup", "scroll_diff(-1)", "Scroll up", show=False, priority=True, id="viewer.page_up"),
        Binding("pagedown", "scroll_diff(1)", "Scroll down", show=False, priority=True, id="viewer.page_down"),
        Binding("d", "switch_source", "Source", show=False, priority=True, id="viewer.source"),
        Binding("b", "toggle_files", "File list", show=False, priority=True, id="viewer.files"),
        Binding("v", "toggle_view", "View", show=False, priority=True, id="viewer.view"),
        Binding("right_square_bracket", "jump(1)", "Next change", show=False, priority=True, id="viewer.next_change"),
        Binding("left_square_bracket", "jump(-1)", "Previous change", show=False, priority=True, id="viewer.prev_change"),
        Binding("j", "scroll_line(1)", "Line down", show=False, priority=True, id="viewer.line_down"),
        Binding("k", "scroll_line(-1)", "Line up", show=False, priority=True, id="viewer.line_up"),
        Binding("home", "scroll_start", "Start", show=False, priority=True, id="viewer.top"),
        Binding("end", "scroll_bottom", "End", show=False, priority=True, id="viewer.bottom"),
        # only while the list is hidden: else they are the focused widget's
        Binding("up", "move_file(-1)", "Previous file", show=False, priority=True),
        Binding("down", "move_file(1)", "Next file", show=False, priority=True),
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
        self._note = ""  # the line under the header

    def compose(self) -> ComposeResult:
        yield Label(Text(headline(self._source, self.diff)), id="source")
        if self._turn is not None and self._turn.fallback:
            yield Label(Text(BANNER), id="banner")
        yield Label(Text(""), id="note")
        with Horizontal():
            yield OptionList(*self._options(), id="files")
            yield DiffPane(id="pane")
        yield Label(Text(self._hint()), id="hint")

    def _options(self) -> list[Option]:
        if self.diff is None:
            return []
        options = [Option(FileRow(item), id=f"{self._shown}:{n}") for n, item in enumerate(self.diff.items)]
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

        def keys(*actions: str) -> str:
            return "/".join(key_label(k) for action in actions for k in keymap.keys_for(action))

        # the main keys, in 80 columns; `/keys` lists the rest
        parts = [
            ("file", "Up/Down"),
            ("source", keys("viewer.source") if self._read_uncommitted else ""),
            ("list", keys("viewer.files")),
            ("view", keys("viewer.view")),
            ("change", keys("viewer.next_change", "viewer.prev_change")),
            ("close", close_label(keymap, with_q=True) if keymap.keys_for("dialog.close") else ""),
        ]
        return " · ".join(f"{key} {does}" for does, key in parts if key)

    def on_mount(self) -> None:
        self.query_one(DiffPane).set_split(cast("AgentApp", self.app).diff_split)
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
        self._message(why)

    def _say(self, text: str) -> None:
        """The one-line note under the header; `text` is already safe to show."""
        self._note = text
        note = self.query_one("#note", Label)
        note.update(Text(text, no_wrap=True, overflow="ellipsis"))
        note.display = bool(text)

    def _head(self) -> None:
        """The source and its file count, and the current file while the list is hidden."""
        if self._reading:
            text = f"{UNCOMMITTED} · loading…"
        else:
            text = headline(self._source, self.diff)
            files = self.query_one(OptionList)
            index = files.highlighted
            if not files.display and self.diff is not None and index is not None and index < len(self.diff.items):
                prefix = f"{text} · "
                room = self.app.size.width - 2 - cell_len(prefix)  # the line's padding is 2
                text = prefix + shorten(escape_display(self.diff.items[index].path), room)
        self.query_one("#source", Label).update(Text(text, no_wrap=True, overflow="ellipsis"))

    def on_resize(self) -> None:
        if self.query("#source"):
            self._head()

    # the source

    def _switch_to(self, source: str, diff: ChangeSet | None) -> None:
        self.workers.cancel_group(self, "diff-file")
        self._source, self.diff = source, diff
        self._shown += 1
        files = self.query_one(OptionList)
        files.clear_options()
        files.add_options(self._options())
        self._select_first()
        self._head()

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
            self._head()
            self.run_worker(
                self._read(self._read_uncommitted, self._request), group="diff-source", exclusive=True, exit_on_error=False
            )

    def _stop_reading(self) -> None:
        """Back to the last turn, which never left the screen; a result that still comes is not wanted."""
        self._reading = False
        self._request += 1
        self._head()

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
        self._say("")
        self._head()
        self._message("loading…")
        self.run_worker(self._load(self.diff, item), group="diff-file", exclusive=True, exit_on_error=False)

    async def _load(self, diff: ChangeSet, item: DiffItem) -> None:
        try:
            loaded = await self._loader(diff, item)
        except Exception as error:  # git failed, the store is gone: shown in the pane, never raised into the app
            if diff is self.diff:
                self._message(f"Could not load this file: {escape(str(error)[:200])}", palette().error)
            return
        if diff is self.diff and (pane := self._pane()) is not None:
            pane.show(loaded)

    def _pane(self) -> DiffPane | None:
        """None while the screen is being removed."""
        found = self.query(DiffPane)
        return found.first() if found else None

    def _message(self, text: str, style: Style = DIM) -> None:
        if (pane := self._pane()) is not None:
            pane.show_message(text, style)

    # the layout and the movement

    def action_toggle_files(self) -> None:
        files = self.query_one(OptionList)
        files.display = not files.display
        (files if files.display else self.query_one(DiffPane)).focus()
        self._say("")
        self._head()

    def action_toggle_view(self) -> None:
        pane = self.query_one(DiffPane)
        if pane.text_width < SPLIT_WIDTH:
            self._say(TOO_NARROW)
            return
        self._say("")
        app = cast("AgentApp", self.app)
        app.diff_split = app.diff_split is False  # where there is room, None is side by side
        pane.set_split(app.diff_split)

    @on(DiffPane.Widened)
    def _widened(self) -> None:
        if self._note == TOO_NARROW:
            self._say("")

    def action_move_file(self, direction: int) -> None:
        files = self.query_one(OptionList)
        if files.display:
            raise SkipAction
        files.action_cursor_down() if direction > 0 else files.action_cursor_up()

    def action_jump(self, direction: int) -> None:
        self.query_one(DiffPane).jump(direction)

    def action_scroll_line(self, direction: int) -> None:
        pane = self.query_one(DiffPane)
        pane.scroll_to(y=pane.scroll_offset.y + direction, animate=False)

    def action_scroll_start(self) -> None:
        self.query_one(DiffPane).scroll_home(animate=False)

    def action_scroll_bottom(self) -> None:
        self.query_one(DiffPane).scroll_end(animate=False)

    def action_scroll_diff(self, direction: int) -> None:
        pane = self.query_one(DiffPane)
        pane.scroll_page_down() if direction > 0 else pane.scroll_page_up()
