"""The status bar's phase line: pure formatting, the clock-driven timer, token rate and bounded redraws."""

from __future__ import annotations

import pytest
from core.engine.events import Phase
from src.tui.widgets.status import StatusBar, format_elapsed, format_phase
from textual.app import App, ComposeResult


class Harness(App[None]):
    def compose(self) -> ComposeResult:
        yield StatusBar()


class Clock:
    def __init__(self) -> None:
        self.now = 100.0

    def __call__(self) -> float:
        return self.now


def activity(bar: StatusBar) -> str:
    return bar.line.split(" · ", 4)[-1]


@pytest.mark.parametrize(("seconds", "text"), [(0, "0s")])
def test_format_elapsed(seconds: float, text: str) -> None:
    assert format_elapsed(seconds) == text






def test_format_phase_with_tokens_and_rate() -> None:
    assert format_phase("writing", "", 1, 50, 2, 48, 21) == "● writing reply · step 1/50 · 2s · 48 tok · 21 tok/s"
    assert format_phase("writing", "", 1, 50, 0, 48, None) == "● writing reply · step 1/50 · 0s · 48 tok"






def test_markup_in_a_tool_name_shows_literally() -> None:
    assert "[bold]" in format_phase("running", "[bold]x", 1, 50, 0, None, None)






async def test_tokens_grow_and_a_rate_shows_after_half_a_second() -> None:
    clock = Clock()
    async with Harness().run_test() as pilot:
        bar = pilot.app.query_one(StatusBar)
        bar.clock = clock
        bar.busy = True
        bar.set_phase(Phase("waiting", 1, 50))
        bar.set_phase(Phase("writing", 1, 50))
        bar.add_reply_chars(80)
        clock.now += 0.2
        bar._tick()
        assert activity(bar).endswith("· 20 tok")
        bar.add_reply_chars(160)
        clock.now += 1.8
        bar._tick()
        assert activity(bar).endswith("· 60 tok · 30 tok/s")






async def test_no_tokens_outside_the_writing_phase() -> None:
    async with Harness().run_test() as pilot:
        bar = pilot.app.query_one(StatusBar)
        bar.busy = True
        bar.set_phase(Phase("running", 1, 50, "bash"))
        bar.add_reply_chars(400)
        bar._tick()
        assert " tok" not in bar.line






async def test_clear_phase_and_idle_remove_the_dot() -> None:
    async with Harness().run_test() as pilot:
        bar = pilot.app.query_one(StatusBar)
        bar.busy = True
        bar.set_phase(Phase("running", 1, 50, "bash"))
        bar.clear_phase()
        assert "●" in bar.line  # still busy: back to today's line
        assert "● working" in bar.line
        bar.set_phase(Phase("running", 1, 50, "bash"))
        bar.busy = False
        assert "●" not in bar.line
        bar.busy = True
        assert "● working" in bar.line


