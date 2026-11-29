"""The repo map is built after mount from the `@` index's files; a failing build is a warning (R6)."""

from __future__ import annotations

from pathlib import Path

from core.engine.guardrails.setup import Guardrails
from core.engine.provider.base import Done, TextDelta
from core.engine.repomap.map import RepoMap, Signals
from src.tui.widgets.transcript import NoticeEntry

from tests.tui.conftest import AppFactory, until

REPLY = [TextDelta("ok"), Done(1, 1)]


async def test_map_is_built_after_mount(make_app: AppFactory, tmp_path: Path) -> None:
    (tmp_path / "a.py").write_text("def alpha(): ...\n")
    rm = RepoMap(tmp_path, Guardrails.off(tmp_path))
    app = make_app([REPLY], workspace=tmp_path, repomap=rm)
    async with app.run_test() as pilot:
        await until(pilot, lambda: rm.ready)
        assert "def alpha()" in (rm.render(Signals(set(), set()), 5000) or "")


class Failing(RepoMap):
    def build(self, files) -> None:
        raise RuntimeError("boom\x1b")


async def test_a_failing_build_is_one_escaped_warning(make_app: AppFactory, tmp_path: Path) -> None:
    (tmp_path / "a.py").write_text("x = 1\n")
    app = make_app([REPLY], workspace=tmp_path, repomap=Failing(tmp_path, Guardrails.off(tmp_path)))
    async with app.run_test() as pilot:
        await until(pilot, lambda: any("repo map build failed: boom\\x1b" in e.text for e in app.query(NoticeEntry)))
