"""The scrolling conversation: user messages, streamed replies, tool calls and notices."""

from __future__ import annotations

import re
from collections.abc import Sequence
from typing import Any, Literal, cast

from engine.session import TranscriptItem
from rich.cells import cell_len
from rich.color import Color as RichColor
from rich.color import ColorType
from rich.segment import Segment
from rich.style import Style
from rich.terminal_theme import TerminalTheme
from rich.text import Text
from sdk.text import escape
from sdk.tools.base import Preview, ToolResult
from textual.color import Color
from textual.containers import VerticalScroll
from textual.content import Content
from textual.geometry import Region, Size
from textual.layout import DockArrangeResult
from textual.message import Message
from textual.strip import Strip
from textual.widget import Widget
from textual.widgets import Collapsible, Markdown, Static
from textual.widgets.markdown import MarkdownStream

from src.ui.find import row_of
from src.ui.styles import (
    ICONS,
    MARK_USER,
    Outcome,
    ansi_output,
    diff_text,
    notice_text,
    palette,
    tool_title,
)

REPLAY_BATCH = 500  # entries mounted at once when a saved conversation is redrawn


def _readable(text: str) -> str:
    """`escape(text)` per line and per tab, so line breaks and tabs stay as they are."""
    return "\n".join("\t".join(escape(part) for part in line.split("\t")) for line in text.split("\n"))


def _themed(style: Style | None, theme: TerminalTheme) -> Style | None:
    """`style` with a standard ANSI colour written as the theme's own colour, the way the text beside it is drawn."""
    if style is None or style.color is None or style.color.type != ColorType.STANDARD:
        return style
    number = style.color.number
    return style + Style(color=RichColor.from_triplet(theme.ansi_colors[number])) if number is not None else style


class Searchable:
    """Mixin of the four kinds of entry: what find looks at, and what a copy takes."""

    _folded = ""
    _folded_from = -1  # the length of the text it was folded from

    def search_text(self) -> str:
        raise NotImplementedError

    def copy_text(self) -> str:
        return self.search_text()

    def folded(self) -> str:
        """`search_text` casefolded, redone only when its length changed."""
        text = self.search_text()
        if len(text) != self._folded_from:
            self._folded, self._folded_from = text.casefold(), len(text)
        return self._folded


class GutterMark:
    """Mixin: writes `gutter_mark` over the first cells of the widget's left padding, on row `gutter_row`.

    Listed before the widget class in the bases. The padding keeps wrapped rows indented, so the mark
    needs no extra widget. Skipped when the widget is narrower than the mark or the crop does not start at 0."""

    gutter_mark: Text | None = None
    gutter_row: int = 0

    def set_gutter(self, mark: Text | None, row: int | None = None) -> None:
        self.gutter_mark = mark
        if row is not None:
            self.gutter_row = row
        cast("Widget", self).refresh()

    def render_lines(self, crop: Region) -> list[Strip]:
        strips = cast("Any", super()).render_lines(crop)
        mark = self.gutter_mark
        if mark is None or crop.x != 0 or not crop.y <= self.gutter_row < crop.bottom:
            return strips
        i = self.gutter_row - crop.y
        if i >= len(strips):
            return strips
        strip: Strip = strips[i]
        padding = cast("Widget", self).styles.padding.left
        if strip.cell_length < min(cell_len(mark.plain), padding):
            return strips
        base = next(iter(strip), None)  # keep the padding's background under the mark
        theme = cast("Widget", self).app.ansi_theme
        shown = [Segment(seg.text, _themed(seg.style, theme)) for seg in Content.from_rich_text(mark).render_segments()]
        if base is not None and base.style is not None:
            shown = [Segment(seg.text, base.style + seg.style if seg.style else base.style) for seg in shown]
        width = min(sum(seg.cell_length for seg in shown), padding)  # never over the text
        drawn = Strip(shown).crop(0, width)
        strips[i] = Strip([*drawn, *strip.crop(width, strip.cell_length)], strip.cell_length)
        return strips


class UserEntry(Searchable, GutterMark, Static):
    DEFAULT_CSS = """
    UserEntry { margin: 1 0 0 0; padding: 0 0 0 2; background: transparent; }
    UserEntry:first-child { margin-top: 0; }
    """

    def __init__(self, text: str, label: str | None = None) -> None:
        body = Text()
        if label:
            body.append(f"{label}\n", "dim")
            body.append(_readable(text))  # a custom command's prompt comes from a file: no escape sequences
        else:
            body.append(text)
        super().__init__(body)
        self.gutter_mark = Text(MARK_USER)
        self.gutter_row = 1 if label else 0
        self.text = text
        self.label = label
        self.body = body
        self.turn: int | None = None  # set by Transcript on the first entry of a turn

    def search_text(self) -> str:
        return self.body.plain

    def copy_text(self) -> str:
        return self.text  # as typed, without the label


class AssistantEntry(Searchable, GutterMark, Markdown):
    DEFAULT_CSS = """
    AssistantEntry { padding: 0 0 0 2; margin: 0; }
    AssistantEntry > .newest { margin-bottom: 0; }
    """

    def __init__(self, text: str = "") -> None:
        # model text must not open the browser by itself
        super().__init__(text, open_links=False)
        self.gutter_mark = Text("● ", palette().accent)
        self.text = text
        self._stream: MarkdownStream | None = None

    def mount(self, *widgets: Widget, before: Any = None, after: Any = None) -> Any:
        """The newest block has no bottom margin, so a reply leaves no blank row after it.

        Every mount goes through here (`mount_all` calls it, and so does a streamed list or quote that
        replaces its block), so the last block always carries the class. A class set here, not a
        `:last-child` rule: that selector costs about 40% more when many replies mount."""
        if widgets and before is None and after is None:
            if self.children:
                self.children[-1].remove_class("newest")  # no longer last: the default gap again
            widgets[-1].add_class("newest")
        return super().mount(*widgets, before=before, after=after)

    def search_text(self) -> str:
        return self.text  # the Markdown source

    @property
    def markdown(self) -> AssistantEntry:
        return self

    def on_mount(self) -> None:
        accent = self.app.current_theme.accent  # a plain hex colour, not `auto`
        if accent is not None:
            self.set_gutter(Text("● ", Style(color=Color.parse(accent).rich_color)))

    async def write(self, delta: str) -> None:
        if self._stream is None:
            self._stream = Markdown.get_stream(self)
        self.text += delta
        await self._stream.write(delta)

    async def finish(self) -> None:
        if self._stream is not None:
            await self._stream.stop()
            self._stream = None


class NoticeEntry(Searchable, GutterMark, Static):
    DEFAULT_CSS = "NoticeEntry { margin: 0 0 0 2; padding: 0 0 0 2; }"

    def __init__(self, level: Literal["info", "warn", "error"], text: str, icon: str | None = None) -> None:
        rendered = notice_text(level, text, icon)
        style = palette().notice[level]
        super().__init__(Text(text, style))
        self.gutter_mark = Text(f"{icon or ICONS[level]} ", style)
        self.text = rendered.plain
        self.message = text

    def search_text(self) -> str:
        return self.message


def _title(text: Text) -> str:
    """A title Textual shows as written. Collapsible parses a `str` title as markup, and
    `markup.escape` is not safe for every input (`[$var]`, backslashes); a `Content` is never parsed.
    Collapsible accepts it at runtime although its hint says `str`."""
    return cast("str", Content.from_rich_text(text))


def _child_line(label: str, summary: str, outcome: Outcome) -> Text:
    return tool_title(label, summary, outcome)


class ToolEntry(Searchable, Collapsible):
    """One tool call: `label · summary`, with the output (and the applied diff) inside."""

    DEFAULT_CSS = """
    ToolEntry { background: transparent; border-top: none; padding: 0; }
    ToolEntry > CollapsibleTitle { padding: 0 0 0 1; }
    ToolEntry > Contents { margin: 0 0 0 4; padding: 0 0 0 1; border-left: solid $foreground 30%; }
    """

    def __init__(self, label: str, summary: str | None = None, task: bool = False) -> None:
        """`summary` given: a finished call that is only shown (a replayed one), with nothing inside.

        `task`: a running `task` call, open while it runs and folded when it ends."""
        running_task = task and summary is None
        super().__init__(
            title=_title(tool_title(label, summary or "", "replayed" if summary is not None else None)),
            collapsed=not running_task,
            collapsed_symbol="",
            expanded_symbol="",
        )
        self.label = label
        self.finished = summary is not None
        self.is_task = running_task
        self.summary = summary or ""
        self.detail = ""
        self._shown = ""  # `detail` as it is on screen: no escape sequences
        self._lines: dict[Static, str] = {}  # the text of a task's child lines
        self._children: dict[str, tuple[Static, str]] = {}  # a task's child calls: line and label, by child call id

    def scroll_visible(self, *args: Any, **kwargs: Any) -> None:
        """Nothing: `Collapsible` calls this after every fold and unfold, which would move the conversation."""

    def search_text(self) -> str:
        return "\n".join([self.label, self.summary, self._shown, *self._lines.values()])

    def copy_text(self) -> str:
        return f"{self.label}\n{self._shown}" if self._shown else self.label

    def _child(self, line: Static, text: Text) -> None:
        self._lines[line] = text.plain
        line.update(text)

    async def add_child(self, call_id: str, label: str) -> None:
        """A tool call of a task's child, as a line inside the block."""
        if (earlier := self._children.get(call_id)) is not None and earlier[1]:
            self._child(earlier[0], _child_line(earlier[1], "ended", "ended"))  # the id was reused before it finished
        text = _child_line(label, "", None)
        line = Static(text)
        self._lines[line] = text.plain
        self._children[call_id] = (line, label)
        await self.query_one(Collapsible.Contents).mount(line)
        if isinstance(self.parent, Transcript):
            self.parent.added(self)

    async def finish_child(self, call_id: str, result: ToolResult) -> None:
        if (child := self._children.get(call_id)) is not None:
            line, label = child
            self._child(line, _child_line(label, result.summary, "error" if result.is_error else "ok"))
            self._children[call_id] = (line, "")  # finished: the interrupt pass leaves it alone

    async def finish(self, result: ToolResult | None, preview: Preview | None, applied: bool, note: str = "") -> None:
        self.finished = True
        summary = self.summary = note or (result.summary if result else "")
        outcome: Outcome = "ended" if note or result is None else ("error" if result.is_error else "ok")
        self.title = _title(tool_title(self.label, summary, outcome))
        for line, child_label in self._children.values():
            if child_label:  # a child call that never finished (the task was interrupted)
                self._child(line, _child_line(child_label, note or "ended", "ended"))
        parts: list[Text] = []
        details: list[str] = []
        shown: list[str] = []
        if result is not None and applied and preview is not None and preview.kind in ("diff", "content"):
            dark = self.app.current_theme.dark
            parts.append(diff_text(preview.body, dark) if preview.kind == "diff" else Text(preview.body.expandtabs(4)))
            details.append(preview.body)
            # A lone `\r` breaks the line in a highlighted diff and is not drawn in plain text.
            breaks = re.sub(r"\r\n?", "\n", preview.body) if preview.kind == "diff" else preview.body.replace("\r", "")
            shown.append(ansi_output(breaks).plain)
            self.collapsed = False
        if result is not None and result.output:
            output = ansi_output(result.display) if result.display is not None else Text(result.output)
            parts.append(output)
            details.append(result.output)
            shown.append(output.plain if result.display is not None else ansi_output(result.output.replace("\r", "")).plain)
        self.detail = "\n".join(details)
        self._shown = "\n".join(shown)
        contents = self.query_one(Collapsible.Contents)
        for part in parts:
            await contents.mount(Static(part))
        if self.is_task:
            self.collapsed = True  # a finished task folds; its lines and report stay inside
        if isinstance(self.parent, Transcript):
            self.parent.added(self)


Entry = UserEntry | AssistantEntry | NoticeEntry | ToolEntry


def _offset(widget: Widget, entry: Widget) -> int:
    """The row of `widget` inside `entry`."""
    row = 0
    node: Widget | None = widget
    while node is not None and node is not entry:
        row += node.virtual_region.y
        node = cast("Widget | None", node.parent)
    return row


def _rendered_row(widget: Widget, needle: str) -> int | None:
    rows = widget.render_lines(Region(0, 0, widget.size.width, widget.size.height))
    return row_of([strip.text for strip in rows], needle)


def _match_row(entry: Entry, needle: str, height: int) -> int:
    """The row of `entry` that holds the first match; 0 when no row does. `height` is the view's."""
    if isinstance(entry, AssistantEntry):  # the source is what was searched: the block that holds the match's line
        folded = entry.folded()
        at = folded.find(needle.casefold())
        line = folded.count("\n", 0, max(at, 0))
        for block in entry.children:
            source = getattr(block, "source_range", None)
            if source is not None and source[0] <= line < source[1]:
                if block.size.height > height:  # its top would leave the match below the view
                    for leaf in block.walk_children(Widget, with_self=True):
                        if not leaf.children and (row := _rendered_row(leaf, needle)) is not None:
                            return _offset(leaf, entry) + row
                return _offset(block, entry)
        return 0
    if isinstance(entry, ToolEntry):
        if entry.collapsed:
            return 0
        widgets = [*entry.query_one(Collapsible.Contents).children]
    else:
        widgets = [entry]
    for widget in widgets:
        row = _rendered_row(widget, needle)
        if row is not None:
            return _offset(widget, entry) + row
    return 0


class Transcript(VerticalScroll):
    DEFAULT_CSS = """
    Transcript { height: 1fr; }
    Transcript > .found { background: $accent 30%; }
    Transcript:ansi > .found { background: ansi_blue; }
    """

    class BelowChanged(Message):
        """`below` turned true or false."""

    def __init__(self, id: str | None = None) -> None:
        super().__init__(id=id)
        self._tools: dict[str, ToolEntry] = {}
        self._assistant: AssistantEntry | None = None
        self._turns = 0
        self.latest_turn = 0  # token of the newest turn, set before its first entry is mounted
        self._open: int | None = None  # token of the running turn: a user entry drawn meanwhile joins it
        self._last: dict[int, Widget] = {}  # turn token -> the last widget it ended with
        self._ended: list[int] = []  # tokens of the turns that ended, oldest first
        # The entry at the top and its row from the view's top, while not at the end; None: the anchor follows.
        self._top: tuple[Widget, int] | None = None
        self._holding = False  # `_hold` is scrolling: that is not the user choosing another top entry
        self.below = False  # something was added below the view while not following
        self._released = False  # the anchor was let go of; Textual may have taken it back since
        self._finding = False  # the find bar is open: the view stays, also at the end
        self._news = False  # something was added while all was in view: `_settle` sees whether it still is
        self._unplaced = 0  # refreshes to wait before the end is where the size says: something was just added
        self._waiting = False  # `_placed` is scheduled
        self._moves = 0  # counts the moves of the view: a reveal that is overtaken is dropped

    def on_mount(self) -> None:
        self.anchor()  # follow the newest text until the user scrolls away, and again once back at the end

    def arrange(self, size: Size, optimal: bool = False) -> DockArrangeResult:
        """Anchor only while the content is taller than the view and the find bar is closed.

        An anchored widget that fits is drawn at its bottom. The compositor reads the anchor right after this call,
        so content that outgrows or shrinks into the view in one step is placed right in the same layout."""
        result = super().arrange(size, optimal)
        if not optimal:
            height = self.container_size.height - self.scrollbar_size_horizontal
            self._anchored = not self._finding and result.spatial_map.total_region.bottom > height
        return result

    def at_end(self) -> bool:
        return self.scroll_y >= self.max_scroll_y

    def to_bottom(self) -> None:
        self._moves += 1
        if self._finding:  # go there and stay: only closing the bar starts following again
            self.scroll_to(y=self.max_scroll_y, animate=False, immediate=True)
            self.hold()
            self._end_in_view()
        else:
            self._follow()

    def anchor(self, anchor: bool = True) -> None:
        self._released = False
        super().anchor(anchor)

    def release_anchor(self) -> None:
        """Every scroll of the user comes through here, also one with nowhere to go."""
        super().release_anchor()
        self._released = True
        self.call_after_refresh(self._settle)

    def set_finding(self, finding: bool) -> None:
        self._finding = finding
        if not finding:
            self.call_after_refresh(self._settle)

    def _settle(self) -> None:
        """After a layout: nothing is new below a view of the end, and it follows (the find bar closed), however it
        got there."""
        if self._top is None and not self._released and not self._finding:
            return
        if not self.at_end():
            if self._news:
                self._set_below(True)
            return
        # `scroll_target_y`: an animated scroll up has not moved yet
        if not self._finding and self.scroll_target_y >= self.max_scroll_y:
            self._follow()
        else:
            self._end_in_view()

    def _end_in_view(self) -> None:
        """A held view shows the end, so nothing is new below it, unless what was just added is not laid out yet: the
        size is the old one then, and the next refresh tells."""
        if self._unplaced:
            if not self._waiting:
                self._waiting = True
                self.call_after_refresh(self._placed)
            return
        if self.max_scroll_y > 0:
            self._news = False
        self._set_below(False)

    def _placed(self) -> None:
        self._waiting = False
        self._unplaced = max(self._unplaced - 1, 0)  # counted down: an entry that takes no room never changes the size
        self._settle()

    def on_resize(self) -> None:
        self.call_after_refresh(self._settle)  # after a `_hold` that already waits

    def _follow(self) -> None:
        self._top = None
        self._news = False
        self._set_below(False)
        self.anchor()

    def hold(self) -> None:
        """Stop following: what is on screen stays, also at the end."""
        self.release_anchor()
        y = round(self.scroll_y)
        self._top = next(((c, c.virtual_region.y - y) for c in self.children if c.virtual_region.bottom > y), None)

    def view(self) -> object:
        """Where the view is, for `restore_view`: following, or the entry held at the top."""
        return self._top

    def restore_view(self, view: object) -> None:
        self._moves += 1
        if view is None:
            self._follow()
            return
        self._top = cast("tuple[Widget, int]", view)
        self.call_after_refresh(self._hold)

    def reveal(self, entry: Entry, needle: str) -> bool:
        """Show the first line of `entry` with `needle` (its top without one), about a third down the view.
        True when a folded tool call was opened for it."""
        opened = False
        if (
            isinstance(entry, ToolEntry)
            and entry.collapsed
            and needle
            and needle.casefold() not in f"{entry.label}\n{entry.summary}".casefold()  # not in its title
        ):
            entry.collapsed = False
            opened = True
        self._moves += 1
        move = self._moves

        def scroll() -> None:
            if move != self._moves or not entry.is_attached:
                return
            height = self.scrollable_content_region.height
            row = _match_row(entry, needle, height) if needle else 0
            y = entry.virtual_region.y + row - height // 3
            self.scroll_to(y=y, animate=False, immediate=True)
            self.hold()

        self.call_after_refresh(scroll)
        return opened

    def _set_below(self, below: bool) -> None:
        if below != self.below:
            self.below = below
            self.post_message(self.BelowChanged())

    def added(self, entry: Widget) -> None:
        """`entry` appeared or grew: news for the user when it reaches below a view that is not following."""
        if self._top is None and not self._finding:
            return
        self._unplaced = 2
        if self.below:
            return
        if self.max_scroll_y <= 0:  # all was in view: only the layout shows whether this is below
            self._news = True
            self.call_after_refresh(self._settle)
            return
        if entry is not self.children[-1]:  # the last one is below by definition: no need to place it
            region = entry.virtual_region  # placing an entry that is off screen lays everything out: not for every delta
            if region.bottom < self.scroll_y + self.scrollable_content_region.height:
                return
        self._set_below(True)

    def _note_top(self) -> None:
        y = self.scroll_y
        self._top = None
        if self.at_end():
            if not self._finding:  # under the find bar the view is held at the end too
                self._set_below(False)
                return
            self._end_in_view()
        self._top = next(((c, c.virtual_region.y - round(y)) for c in self.children if c.virtual_region.bottom > y), None)

    def watch_scroll_y(self, old_value: float, new_value: float) -> None:
        super().watch_scroll_y(old_value, new_value)
        if self._holding:
            return
        if self._top is not None and new_value < old_value > self.max_scroll_y:
            # Textual pulled the view back to the new end as the content shrank: not the user choosing a position
            self.call_after_refresh(self._rehold)
        else:
            self._note_top()

    def _rehold(self) -> None:
        self._hold()
        self._note_top()  # what is on screen now, where the held place could not be given back

    def watch_virtual_size(self, old_size: Size, new_size: Size) -> None:
        """Something grew or shrank, maybe above the view: put the top entry back once it is laid out."""
        self._unplaced = 0  # laid out
        if self._finding and self._assistant is not None and new_size.height > old_size.height:
            self._news = True  # a reply's text is drawn some time after `added`: `_settle` sees whether it is in view
        if self._top is not None:
            self.call_after_refresh(self._hold)
        if self._top is not None or self._released:  # not while following: nothing to do per streamed piece
            self.call_after_refresh(self._settle)

    def _hold(self) -> None:
        if self._top is None:
            return
        child, offset = self._top
        if not child.is_attached:  # removed (`/undo`): hold what is at the top now
            self._note_top()
            return
        region = child.virtual_region
        y = region.y - max(offset, 1 - region.height)  # an entry that shrank stays in view
        if y != self.scroll_y:
            self._holding = True
            try:
                self.scroll_to(y=y, animate=False, immediate=True)
            finally:
                self._holding = False

    def entries(self) -> list[Entry]:
        return [c for c in self.children if isinstance(c, Entry)]

    def last_reply(self) -> str | None:
        """The Markdown source of the newest reply with text that is not still being written."""
        for child in reversed(self.children):
            if isinstance(child, AssistantEntry) and child is not self._assistant and child.text.strip():
                return child.text
        return None

    async def add_user(self, text: str, label: str | None = None) -> int:
        """Show a user message (with a dim `label` line above it, e.g. the custom command); returns the turn's token.
        While a turn is open the message was sent mid-turn: it joins that turn."""
        await self.end_assistant()  # what the model says next answers this message: a new entry below it
        entry = UserEntry(text, label)
        if self._open is None:
            self._begin(entry)
        token = self.latest_turn
        await self._add(entry)
        return token

    def _begin(self, entry: UserEntry) -> None:
        self._turns += 1
        self.latest_turn = self._open = entry.turn = self._turns

    def join_running(self) -> None:
        """A turn runs whose start is not known here (this client attached meanwhile): what is drawn until it ends
        belongs to it, and it cannot be removed."""
        self._open = self.latest_turn = 0

    def turn_started(self) -> None:
        """The user entry drawn last is the first of its turn. News only after `join_running`: the turn had not drawn it
        yet, so its start is known after all."""
        if self._open != 0:
            return
        entry = next((c for c in reversed(self.children) if isinstance(c, UserEntry)), None)
        if entry is not None:
            self._begin(entry)

    def close_turn(self) -> None:
        """No turn is open any more (also when its `end_turn` never came): the next user message starts one."""
        self._open = None

    def end_turn(self, token: int) -> None:
        """The turn's widgets are all drawn: what is added from here on does not belong to it."""
        self._open = None
        if last := next(iter(reversed(self.children)), None):
            self._last[token] = last
            self._ended.append(token)

    async def write_assistant(self, delta: str) -> None:
        if self._assistant is None:
            self._assistant = AssistantEntry()
            await self._add(self._assistant)
        await self._assistant.write(delta)
        self.added(self._assistant)

    async def end_assistant(self) -> None:
        if self._assistant is not None:
            entry, self._assistant = self._assistant, None
            await entry.finish()

    async def add_tool(self, call_id: str, label: str, task: bool = False) -> ToolEntry:
        await self.end_assistant()
        entry = ToolEntry(label, task=task)
        self._tools[call_id] = entry
        await self._add(entry)
        return entry

    def tool(self, call_id: str) -> ToolEntry | None:
        return self._tools.get(call_id)

    async def close_open_tools(self, note: str) -> None:
        for entry in self._tools.values():
            if not entry.finished:
                await entry.finish(None, None, False, note)

    async def add_notice(
        self, level: Literal["info", "warn", "error"], text: str, icon: str | None = None
    ) -> None:
        await self.end_assistant()
        await self._add(NoticeEntry(level, text, icon))

    async def replay(self, items: Sequence[TranscriptItem]) -> None:
        """Redraw a saved conversation. Tool entries come back collapsed, with their summary and no diff.

        The entries are mounted in batches: one at a time, a session of a few thousand messages takes
        far too long to draw.
        """
        await self.end_assistant()
        entries = self._entries(items)
        for start in range(0, len(entries), REPLAY_BATCH):
            await self.mount_all(entries[start : start + REPLAY_BATCH])
        self.to_bottom()

    @staticmethod
    def _entries(items: Sequence[TranscriptItem]) -> list[Widget]:
        entries: list[Widget] = []
        for item in items:
            match item.kind:
                case "user":
                    entries.append(UserEntry(item.text))
                case "assistant":
                    entries.append(AssistantEntry(item.text))
                case "tool":
                    entries.append(ToolEntry(item.text, item.summary))
                case "notice":
                    entries.append(NoticeEntry("info", item.text))
        return entries

    async def replay_turn(self, items: Sequence[TranscriptItem]) -> None:
        """Draw a turn that `/redo` brought back (collapsed tool entries, like a replay) as an ended turn: a later
        `/undo` removes it again, from its user entry to its last entry."""
        await self.end_assistant()
        entries = self._entries(items)
        first = next((e for e in entries if isinstance(e, UserEntry)), None)
        token = 0
        if first is not None:
            self._turns += 1
            token = self.latest_turn = first.turn = self._turns
        if entries:
            await self.mount_all(entries)
            self.added(entries[-1])
            if token:
                self.end_turn(token)

    async def remove_turn(self, token: int) -> bool:
        """Remove one turn: its user entry through the last widget it ended with, not what came after.

        A turn that never ended (its message never reached the agent) loses only its user entry.
        False when the turn is not on screen.
        """
        self._open = None  # a turn is removed only once it is over
        await self.end_assistant()
        children = list(self.children)
        start = next((i for i, c in enumerate(children) if isinstance(c, UserEntry) and c.turn == token), None)
        if start is None:
            return False
        last = self._last.pop(token, None)
        stop = children.index(last) + 1 if last in children else start + 1
        removed = children[start : max(stop, start + 1)]
        self._tools = {call_id: tool for call_id, tool in self._tools.items() if tool not in removed}
        if token in self._ended:
            self._ended.remove(token)
        await self.remove_children(removed)
        return True

    async def remove_last_turn(self) -> bool:
        """Remove the newest turn that ended. False when there is none."""
        return bool(self._ended) and await self.remove_turn(self._ended[-1])

    async def clear_all(self) -> None:
        self._open = None
        await self.end_assistant()
        self._tools.clear()
        self._last.clear()
        self._ended.clear()
        await self.remove_children()
        self.to_bottom()

    async def _add(self, widget: Widget) -> None:
        await self.mount(widget)
        self.added(widget)
