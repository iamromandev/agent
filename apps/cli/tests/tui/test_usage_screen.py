"""/usage in the app: the numbers, closing, arguments, during a turn, resume, escaping."""

from __future__ import annotations

from core.engine.provider.base import Done, TextDelta
from src.tui.screens.usage import UsageScreen
from src.tui.widgets.transcript import NoticeEntry, Transcript
from textual.widgets import Static

from tests.tui.conftest import AppFactory, type_and_send, until


def reply(i: int = 100, o: int = 20) -> list:
    return [TextDelta("ok"), Done(i, o)]


def _notices(app) -> list[str]:
    return [e.text.split(" ", 1)[1] if " " in e.text else e.text for e in app.query(NoticeEntry)]


def _shown(app) -> str:
    return app.screen.query_one("#usage", Static).render().plain  # type: ignore[union-attr]


def _entries(app) -> int:
    return len(app.query_one(Transcript).children)




async def test_an_empty_session_says_no_model_calls_yet(make_app: AppFactory) -> None:
    app = make_app([])
    async with app.run_test() as pilot:
        await type_and_send(pilot, "/usage")
        await until(pilot, lambda: isinstance(app.screen, UsageScreen))
        assert "No model calls yet" in _shown(app)


