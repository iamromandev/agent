"""The status bar's phase line: pure formatting, the clock-driven timer, token rate and bounded redraws."""

from __future__ import annotations

from engine.events import Phase
from textual.app import App, ComposeResult

from src.ui.widgets.status import StatusBar, format_phase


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


def test_format_phase_with_tokens_and_rate() -> None:
    assert format_phase("writing", "", 1, 50, 2, 48, 21) == "● writing reply · step 1/50 · 2s · 48 tok · 21 tok/s"
    assert format_phase("writing", "", 1, 50, 0, 48, None) == "● writing reply · step 1/50 · 0s · 48 tok"
    assert format_phase("waiting", "thinking", 1, 50, 2, None, None) == "● thinking · step 1/50 · 2s"
    assert format_phase("waiting", "", 1, 50, 2, None, None) == "● waiting for model · step 1/50 · 2s"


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
