"""/repomap: the viewer with the model's text, the off and building states, arguments (R8)."""

from __future__ import annotations

from pathlib import Path

from core.engine.guardrails.setup import Guardrails
from core.engine.repomap.map import HEADER, RepoMap
from src.tui.screens.repomap import RepoMapScreen
from src.tui.widgets.transcript import NoticeEntry
from textual.widgets import Static

from tests.tui.conftest import AppFactory, type_and_send, until


def _notices(app) -> list[str]:
    return [e.text for e in app.query(NoticeEntry)]


def _shown(app) -> str:
    return app.screen.query_one("#repomap", Static).render().plain  # type: ignore[union-attr]


def _said(app, text: str) -> bool:
    return any(text in n for n in _notices(app))


async def test_the_viewer_shows_the_text_the_model_gets_and_the_numbers(make_app: AppFactory, tmp_path: Path) -> None:
    (tmp_path / "a.py").write_text("def alpha(x: int) -> str: ...\n")
    rm = RepoMap(tmp_path, Guardrails.off(tmp_path))
    app = make_app([], workspace=tmp_path, repomap=rm)
    async with app.run_test() as pilot:
        await until(pilot, lambda: rm.ready)
        await type_and_send(pilot, "/repomap")
        await until(pilot, lambda: isinstance(app.screen, RepoMapScreen))
        shown = _shown(app)
        assert HEADER in shown and "def alpha(x: int) -> str" in shown
        assert isinstance(app.screen, RepoMapScreen)
        status = app.screen.status
        assert "tokens" in status and "1 of 1 files listed" in status and "built in" in status
        await pilot.press("escape")
        await until(pilot, lambda: not isinstance(app.screen, RepoMapScreen))


async def test_off_building_and_arguments_are_notices(make_app: AppFactory, tmp_path: Path) -> None:
    app = make_app([])  # no map: off
    async with app.run_test() as pilot:
        await type_and_send(pilot, "/repomap")
        await until(pilot, lambda: _said(app, "repo map is off (AGENT_REPOMAP_SHARE=0)"))
        await type_and_send(pilot, "/repomap x")
        await until(pilot, lambda: _said(app, "/repomap takes no arguments"))
    rm = RepoMap(tmp_path, Guardrails.off(tmp_path))
    rm.cancel()  # never builds
    app = make_app([], workspace=tmp_path, repomap=rm)
    async with app.run_test() as pilot:
        await type_and_send(pilot, "/repomap")
        await until(pilot, lambda: _said(app, "repo map: building…"))


async def test_repomap_is_a_reserved_builtin_with_help(make_app: AppFactory) -> None:
    from core.engine.commands.builtins import BUILTINS
    from evals.tasks import RESERVED

    assert "repomap" in BUILTINS and "repomap" in RESERVED
    app = make_app([])
    async with app.run_test() as pilot:
        await type_and_send(pilot, "/help")
        await until(pilot, lambda: any("/repomap" in n for n in _notices(app)))
