"""Reading back: the view stays put while the session grows, follows again at the bottom, and the keys that move it."""

from __future__ import annotations

import os
import random
from pathlib import Path

import pytest
from engine.checkpoints.store import CheckpointStore
from engine.host.events import UserEntry
from engine.session import TranscriptItem
from sdk.guardrails.setup import Guardrails
from sdk.tools.base import Preview, ToolResult
from textual.containers import VerticalScroll
from textual.pilot import Pilot

from src.ui.app import AgentApp
from src.ui.screens.diff import DiffScreen
from src.ui.widgets.chat_input import ChatInput
from src.ui.widgets.find_bar import FindBar
from src.ui.widgets.key_hints import KeyHints
from src.ui.widgets.transcript import NoticeEntry, ToolEntry, Transcript
from tests.ui.conftest import AppFactory, settled, type_and_send, until


def shown(app: AgentApp) -> list[str]:
    """The conversation's lines on screen, without the two columns the scrollbar changes."""
    region = app.query_one(Transcript).region
    strips = app.screen._compositor.render_strips()
    return [strips[y].text[region.x : region.right - 2] for y in range(region.y, region.bottom)]


async def fill(app: AgentApp, count: int = 40) -> None:
    for i in range(count):
        await app.query_one(Transcript).add_notice("info", f"line {i}")


async def following(pilot: Pilot, transcript: Transcript) -> None:
    await pilot.pause(0.1)
    await until(pilot, lambda: transcript.scroll_y == transcript.max_scroll_y)


async def test_the_view_stays_while_the_session_grows_and_folds(make_app: AppFactory) -> None:
    # Bug caught: a `scroll_end` left in the transcript, a fold that scrolls to itself, or no hold for one above.
    app = make_app()
    async with app.run_test(size=(80, 24)) as pilot:
        await settled(app)
        transcript = app.query_one(Transcript)
        early = await transcript.add_tool("early", "task first", task=True)
        for i in range(12):
            await early.add_child(f"c{i}", f"child {i}")
        await fill(app)
        late = await transcript.add_tool("late", "edit notes.txt")
        await following(pilot, transcript)
        transcript.scroll_to(y=25, animate=False, immediate=True)
        await pilot.pause(0.1)
        before = shown(app)

        async def unchanged(what: str) -> None:
            await pilot.pause(0.2)
            assert shown(app) == before, what

        for i in range(12):
            await transcript.write_assistant(f"paragraph {i}\n\n")
        await unchanged("streamed reply")
        await late.finish(ToolResult("done"), Preview("diff", "edit notes.txt", "+x\n" * 9), True)
        await unchanged("finished tool call with a diff")
        await transcript.add_notice("warn", "something happened")
        await unchanged("notice")
        early.collapsed = True
        await unchanged("a tool call folds above the view")
        early.collapsed = False
        await unchanged("a tool call opens above the view")


async def test_back_at_the_bottom_the_view_follows_again(make_app: AppFactory) -> None:
    # Bug caught: following stops for good after one scroll up.
    app = make_app()
    async with app.run_test(size=(80, 24)) as pilot:
        await settled(app)
        transcript = app.query_one(Transcript)
        await fill(app)
        await following(pilot, transcript)
        transcript.scroll_page_up(animate=False)
        await pilot.pause(0.1)
        for _ in range(3):
            transcript.scroll_page_down(animate=False)
            await pilot.pause(0.05)
        await transcript.write_assistant("the newest words\n\n" * 6)
        await following(pilot, transcript)


async def test_sending_goes_to_the_bottom_but_another_clients_message_does_not(make_app: AppFactory) -> None:
    # Bug caught: `add_user` moves the view (another client would), or one of the ways to send does not.
    app = make_app([[]])
    async with app.run_test(size=(80, 24)) as pilot:
        await settled(app)
        transcript = app.query_one(Transcript)
        await fill(app)
        await following(pilot, transcript)

        async def scroll_up() -> None:
            transcript.scroll_to(y=5, animate=False, immediate=True)
            await pilot.pause(0.1)

        await scroll_up()
        before = shown(app)
        await app._on_port_event(UserEntry("from another client", None))
        await pilot.pause(0.2)
        assert shown(app) == before
        for text in ("hello", "!true", "/new"):
            await scroll_up()
            await type_and_send(pilot, text)
            await settled(app)
            await fill(app)
            await following(pilot, transcript)


async def test_the_hint_says_something_is_new_below_until_the_bottom(make_app: AppFactory) -> None:
    # Bug caught: the hint shows just for scrolling up, stays at the bottom, or is hidden in a low window.
    app = make_app()
    async with app.run_test(size=(80, 18)) as pilot:
        await settled(app)
        transcript, hints = app.query_one(Transcript), app.query_one(KeyHints)
        await fill(app)
        await following(pilot, transcript)
        transcript.scroll_page_up(animate=False)
        await pilot.pause(0.1)
        assert "new below" not in hints.plain and not hints.display
        await transcript.add_notice("info", "news")
        await until(pilot, lambda: hints.plain.startswith("↓ new below · ctrl+end · ") and hints.display)
        transcript.scroll_end(animate=False)
        await until(pilot, lambda: "new below" not in hints.plain and not hints.display)


async def test_the_scroll_keys_move_the_conversation_and_not_the_box(make_app: AppFactory, tmp_path: Path) -> None:
    # Bug caught: the input keeps pageup for itself, the text is touched, or the keys are taken from the diff viewer.
    store = CheckpointStore(
        tmp_path.resolve(), tmp_path.parent / f"{tmp_path.name}-data", Guardrails.off(tmp_path.resolve()), dict(os.environ)
    )
    app = make_app(checkpoints=store)
    async with app.run_test(size=(80, 24)) as pilot:
        await settled(app)
        transcript, chat = app.query_one(Transcript), app.query_one(ChatInput)
        await fill(app, 80)
        await following(pilot, transcript)
        chat.load_text("one\ntwo\nthree")
        chat.move_cursor((1, 2))
        bottom = transcript.scroll_y
        await pilot.press("pageup")
        await until(pilot, lambda: transcript.scroll_y < bottom)
        up = transcript.scroll_y
        await pilot.press("pageup", "pagedown")
        await until(pilot, lambda: transcript.scroll_y == up)
        await pilot.press("ctrl+end")
        await following(pilot, transcript)
        assert (chat.text, chat.cursor_location) == ("one\ntwo\nthree", (1, 2))

        chat.load_text("!seq 300 > big.txt")
        await pilot.press("enter")
        await settled(app)
        chat.load_text("/diff")
        await pilot.press("enter")
        await until(pilot, lambda: isinstance(app.screen, DiffScreen))
        pane = app.screen.query_one("#pane", VerticalScroll)
        await until(pilot, lambda: pane.max_scroll_y > 0)
        await pilot.press("pagedown")
        await until(pilot, lambda: pane.scroll_y > 0)


@pytest.mark.parametrize("way", ["find bar closed", "page down then shorter", "back at the end", "nothing to scroll"])
async def test_a_view_that_ends_up_at_the_end_follows_again(make_app: AppFactory, way: str) -> None:
    # Bug caught: being at the end is noticed only when the view scrolls, so it stays held there.
    app = make_app()
    async with app.run_test(size=(80, 30)) as pilot:
        await settled(app)
        transcript, chat, hints = app.query_one(Transcript), app.query_one(ChatInput), app.query_one(KeyHints)
        await fill(app, 3 if way == "nothing to scroll" else 40)
        await pilot.pause(0.2)

        async def press(*keys: str) -> None:
            await pilot.press(*keys)
            await pilot.pause(0.15)

        async def follows(what: str) -> None:
            for n in range(30):
                await transcript.add_notice("info", f"{what} {n}")
            await following(pilot, transcript)
            assert any(f"{what} 29" in line for line in shown(app)), what
            await until(pilot, lambda: "new below" not in hints.plain)

        if way == "find bar closed":
            await press("ctrl+f")
            await press("enter")
            await follows("enter")
            await press("ctrl+f")
            await press(*"zebra", "enter")
            await follows("no match")
            await press("ctrl+f")
            await pilot.click(chat)
            await pilot.pause(0.15)
            await follows("click")
        elif way == "page down then shorter":
            await press("pagedown")
            chat.load_text("a\nb\nc\nd\ne")  # the box grows: the conversation gets shorter
            await pilot.pause(0.15)
            await follows("after")
        elif way == "back at the end":
            chat.load_text("a\nb\nc\nd\ne")
            await following(pilot, transcript)
            transcript.scroll_to(y=transcript.max_scroll_y - 3, animate=False, immediate=True)
            await transcript.add_notice("info", "news")
            await until(pilot, lambda: "new below" in hints.plain)
            chat.load_text("")  # the box shrinks: what is held now reaches the end
            await until(pilot, lambda: "new below" not in hints.plain)
            await follows("shrunk")
            tool = await transcript.add_tool("one", "bash")
            await tool.finish(ToolResult("x\n" * 8), None, False)
            tool.collapsed = False
            await following(pilot, transcript)
            transcript.scroll_to(y=transcript.max_scroll_y - 2, animate=False, immediate=True)
            await transcript.add_notice("info", "more")
            await until(pilot, lambda: "new below" in hints.plain)
            tool.collapsed = True
            await until(pilot, lambda: "new below" not in hints.plain)
            await follows("folded")
            transcript.scroll_to(y=5, animate=False, immediate=True)
            await pilot.pause(0.1)
            before = shown(app)[:10]
            chat.load_text("a\nb\nc")
            await pilot.pause(0.2)
            chat.load_text("")
            await pilot.pause(0.2)
            assert shown(app)[:10] == before  # scrolled up stays scrolled up
        else:
            await press("pageup")
            assert shown(app)[0].strip().endswith("line 0") and "new below" not in hints.plain and transcript.scroll_y == 0
            await follows("page up")
            await transcript.clear_all()
            await fill(app, 3)
            await pilot.pause(0.2)
            await press("pagedown")
            await follows("page down")


def text_rows(lines: list[str]) -> list[str]:
    """`lines` down to the last one with text."""
    last = max((n for n, line in enumerate(lines) if line.strip()), default=-1)
    return lines[: last + 1]


def kept(app: AgentApp, before: list[str]) -> bool:
    """Every line that had text, and each one above it, is where it was."""
    rows = text_rows(before)
    return shown(app)[: len(rows)] == rows


async def test_with_the_bar_open_only_the_user_moves_the_view(make_app: AppFactory) -> None:
    # Bug caught: at the end (nothing typed, a scroll there, a page key, ctrl+end, Down past the newest) Textual
    # follows again under the open bar, or the view is left neither following nor held after Enter.
    app = make_app()
    async with app.run_test(size=(80, 24)) as pilot:
        await settled(app)
        transcript, hints = app.query_one(Transcript), app.query_one(KeyHints)
        await fill(app)
        await following(pilot, transcript)

        async def press(*keys: str) -> None:
            await pilot.press(*keys)
            await pilot.pause(0.15)

        async def stays(what: str) -> None:
            before = shown(app)
            for n in range(10):
                await transcript.add_notice("info", f"{what} {n}")
            await pilot.pause(0.25)
            assert shown(app) == before, what
            assert "new below" in hints.plain or transcript.below, what

        async def to_the_end() -> None:
            transcript.scroll_end(animate=False)
            await pilot.pause(0.2)

        await press("ctrl+f")
        await stays("opened at the bottom")
        await press("pageup")
        await to_the_end()
        assert not transcript.below
        await stays("scrolled to the end")
        await press("pageup", "pagedown", "pagedown", "pagedown", "pagedown")
        assert transcript.at_end() and not transcript.below
        await stays("paged to the end")
        for keys in (("ctrl+end",), ("up", "down", "down")):
            await press(*keys)
            assert transcript.at_end() and not transcript.below, keys
            await stays(keys[0])
        await press("ctrl+end")
        await press("enter")
        await transcript.add_notice("info", "after the bar")
        await following(pilot, transcript)
        assert "after the bar" in text_rows(shown(app))[-1]


async def test_a_short_conversation_is_drawn_from_the_top_and_follows_once_it_outgrows_the_window(
    make_app: AppFactory,
) -> None:
    # Bug caught: the anchor draws a short conversation at the bottom, stops following after it outgrows the window,
    # or `below` is on while everything is in view.
    app = make_app()
    async with app.run_test(size=(80, 24)) as pilot:
        await settled(app)
        transcript = app.query_one(Transcript)

        async def at_the_top(what: str) -> None:
            await pilot.pause(0.2)
            assert "line 0" in shown(app)[0] and transcript.scroll_y == 0 and not transcript.below, what

        async def outgrows(what: str) -> None:
            for n in range(40):
                await transcript.add_notice("info", f"{what} {n}")
            await following(pilot, transcript)
            assert f"{what} 39" in text_rows(shown(app))[-1] and transcript.scroll_y > 0, what

        async def start_over() -> None:
            await transcript.clear_all()
            await fill(app, 3)

        await start_over()
        await at_the_top("after clear_all")
        await outgrows("one by one")

        await type_and_send(pilot, "/new")
        await settled(app)
        await transcript.clear_all()
        await fill(app, 3)
        await at_the_top("after /new")
        await transcript.write_assistant("in one step\n\n" * 40 + "the last words")
        await following(pilot, transcript)
        assert "the last words" in text_rows(shown(app))[-1]

        await transcript.clear_all()
        await transcript.replay([TranscriptItem("notice", f"line {i}") for i in range(3)])
        await at_the_top("a replay")
        tool = await transcript.add_tool("one", "bash")
        await tool.finish(ToolResult("x\n" * 40), None, False)
        tool.collapsed = False
        await following(pilot, transcript)
        tool.collapsed = True
        await at_the_top("folded back to fit")
        await outgrows("after a fold")

        await start_over()
        await at_the_top("before the bar")
        before = shown(app)
        await pilot.press("ctrl+f")
        await at_the_top("the bar opens")
        assert text_rows(shown(app)) == text_rows(before)
        await transcript.add_notice("info", "news in view")
        await at_the_top("added in view, bar open")
        for n in range(40):
            await transcript.add_notice("info", f"beyond {n}")
        await pilot.pause(0.3)
        assert "line 0" in shown(app)[0] and transcript.scroll_y == 0 and transcript.below


async def test_a_held_entry_that_shrinks_stays_in_view_and_a_scroll_up_under_way_is_not_taken_back(
    make_app: AppFactory,
) -> None:
    # Bug caught: the held offset points past a shrunk entry, or content that arrives during an animated scroll up
    # (the view has not moved yet) makes the view follow again.
    app = make_app()
    async with app.run_test(size=(80, 24)) as pilot:
        await settled(app)
        transcript = app.query_one(Transcript)
        await fill(app, 10)
        tool = await transcript.add_tool("one", "bash")
        await tool.finish(ToolResult("x\n" * 40), None, False)
        tool.collapsed = False
        await fill(app, 80)
        await following(pilot, transcript)
        transcript.scroll_to(y=tool.virtual_region.y + 30, animate=False, immediate=True)
        await pilot.pause(0.1)
        tool.collapsed = True
        await pilot.pause(0.2)
        assert "bash" in shown(app)[0]

        for arriving in (False, True):
            transcript.to_bottom()
            await following(pilot, transcript)
            transcript.scroll_to(y=transcript.max_scroll_y - 20, duration=0.4)
            if arriving:
                await transcript.add_notice("info", "during the scroll")
            await pilot.pause(0.8)
            before = shown(app)
            await transcript.add_notice("info", "after the scroll")
            await pilot.pause(0.2)
            assert not transcript.at_end() and shown(app) == before, arriving


async def test_news_that_is_not_laid_out_yet_stays_news(make_app: AppFactory) -> None:
    # Bug caught: a check that runs between an addition and its layout sees the old size, takes the view for the end
    # and drops the hint for good; or it waits for ever for an entry that takes no room.
    app = make_app()
    async with app.run_test(size=(80, 24)) as pilot:
        await settled(app)
        transcript = app.query_one(Transcript)
        await fill(app)
        await following(pilot, transcript)
        await pilot.press("ctrl+f")

        async def notice() -> None:
            await transcript.add_notice("info", "news")

        async def words() -> None:
            await transcript.write_assistant("more words\n\n")

        for add in (notice, words, words):  # an entry, then one that grows
            for check in (transcript._settle, transcript._note_top, transcript.to_bottom):
                transcript.to_bottom()
                await pilot.pause(0.2)
                assert transcript.at_end() and not transcript.below
                await add()
                assert transcript.at_end()  # not laid out yet
                check()
                await pilot.pause(0.2)
                assert not transcript.at_end() and transcript.below, (add.__name__, check.__name__)

        transcript.to_bottom()
        await pilot.pause(0.2)
        hidden = NoticeEntry("info", "hidden")
        hidden.display = False
        await transcript._add(hidden)
        transcript._settle()
        await until(pilot, lambda: not transcript.below)


@pytest.mark.parametrize("bar_open", [False, True])
async def test_a_fold_above_a_view_held_near_the_end_keeps_the_lines(make_app: AppFactory, bar_open: bool) -> None:
    # Bug caught: Textual pulls the view back to the new end as the content shrinks, and that is taken for the
    # user's own position.
    app = make_app()
    async with app.run_test(size=(80, 24)) as pilot:
        await settled(app)
        transcript = app.query_one(Transcript)
        tool = await transcript.add_tool("one", "bash")
        await tool.finish(ToolResult("x\n" * 30), None, False)
        tool.collapsed = False
        await fill(app)
        await following(pilot, transcript)
        transcript.scroll_to(y=transcript.max_scroll_y - 5, animate=False, immediate=True)
        await pilot.pause(0.1)
        if bar_open:
            await pilot.press("ctrl+f")
            await pilot.pause(0.2)
        before = shown(app)
        tool.collapsed = True
        await pilot.pause(0.3)
        assert shown(app) == before


@pytest.mark.parametrize("seed", [1])
async def test_random_reading_keeps_the_view_where_it_belongs(make_app: AppFactory, seed: int) -> None:
    # Bug caught: some order of new content, keys, scrolls, resizes and find leaves the view moving by itself,
    # not following at the end, above the first row, or `below` on with the end in view.
    rng = random.Random(seed)
    done: list[str] = []
    app = make_app()
    async with app.run_test(size=(80, 24)) as pilot:
        await settled(app)
        transcript, bar = app.query_one(Transcript), app.query_one(FindBar)
        tools: list[ToolEntry] = []
        number = 0

        async def rest() -> None:
            await pilot.pause(0.02)
            await pilot.pause()

        async def press(key: str) -> None:
            await pilot.press(key)
            await rest()

        async def stream() -> None:
            await transcript.write_assistant(f"words {number}\n\n" * rng.randint(1, 4))

        async def notice() -> None:
            await transcript.add_notice("info", f"note {number}")

        async def tool_call() -> None:
            tool = await transcript.add_tool(f"t{number}", f"bash {number}")
            tools.append(tool)
            await tool.finish(ToolResult("out\n" * rng.randint(1, 30)), None, False)
            tool.collapsed = rng.random() < 0.5

        adds = {"stream": stream, "notice": notice, "tool": tool_call}

        async def add(name: str) -> None:
            before = shown(app)
            held = bar.display or not transcript.at_end()
            await adds[name]()
            await rest()
            if held:
                assert kept(app, before), f"adding ({name}) moved the lines"

        async def fold() -> None:
            tool = rng.choice(tools)
            above = tool.virtual_region.bottom <= transcript.scroll_y
            before, held = shown(app), bar.display or not transcript.at_end()
            tool.collapsed = not tool.collapsed
            await rest()
            if above and held:
                assert kept(app, before), "a fold above the view moved the lines"

        async def scroll() -> None:
            row = rng.randint(0, int(transcript.max_scroll_y) + 2)
            transcript.scroll_to(y=row, animate=False, immediate=True)
            await rest()

        async def resize() -> None:
            await pilot.resize_terminal(rng.choice((60, 80, 100)), rng.choice((20, 24, 32)))
            await rest()

        async def find_op() -> None:
            if not bar.display:
                return await press("ctrl+f")
            await press(rng.choice(("1", "2", "o", "backspace", "up", "up", "down", "down", "escape", "enter")))

        ops = [*adds, "fold", "pageup", "pagedown", "scroll", "ctrl+end", "resize", "find", "find", "find"]
        try:
            for step in range(50):
                number = step  # names what this step adds
                name = rng.choice(ops if tools else [op for op in ops if op != "fold"])
                done.append(name)
                if name in adds:
                    await add(name)
                elif name == "fold":
                    await fold()
                elif name == "scroll":
                    await scroll()
                elif name == "resize":
                    await resize()
                elif name == "find":
                    await find_op()
                else:
                    await press(name)
                assert transcript.scroll_y >= 0, "above the first row"
                assert not (transcript.at_end() and transcript.below), "`below` with the end in view"
                if not bar.display and transcript.at_end():
                    await notice()
                    await rest()
                    assert transcript.at_end(), "at the end but not following"
        except AssertionError as exc:
            raise AssertionError(f"seed {seed}, operations {done}: {exc}") from exc
