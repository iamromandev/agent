"""/diff in the app: what it says when there is nothing to show, with arguments, while busy, and when git fails."""

from __future__ import annotations

import os
import shutil
from pathlib import Path

import pytest
from engine.checkpoints.store import CheckpointStore
from sdk.guardrails.setup import Guardrails
from sdk.provider import Done, TextDelta

from cli.tui.screens.diff import DiffScreen
from cli.tui.widgets.transcript import NoticeEntry
from tests.tui.conftest import AppFactory, settled, type_and_send, until

REPLY = [TextDelta("ok"), Done(1, 1)]


def _notices(app) -> list[str]:
    """The notice texts without their icon (a word and a space)."""
    return [e.text.split(" ", 1)[1] if " " in e.text else e.text for e in app.query(NoticeEntry)]


def _store(tmp_path: Path) -> CheckpointStore:
    ws = (tmp_path).resolve()
    return CheckpointStore(ws, tmp_path.parent / f"{tmp_path.name}-data", Guardrails.off(ws), dict(os.environ))


async def test_before_any_turn_there_is_nothing_to_diff(make_app: AppFactory) -> None:
    app = make_app([])
    async with app.run_test() as pilot:
        await type_and_send(pilot, "/diff")
        await until(pilot, lambda: "Nothing to diff" in _notices(app))
        assert not isinstance(app.screen, DiffScreen)


@pytest.mark.skipif(shutil.which("git") is None, reason="needs git")
async def test_a_text_turn_with_checkpoints_says_no_files_changed_without_a_banner(
    make_app: AppFactory, tmp_path: Path
) -> None:
    app = make_app([REPLY], checkpoints=_store(tmp_path))
    async with app.run_test() as pilot:
        await type_and_send(pilot, "hi")
        await settled(app)
        await type_and_send(pilot, "/diff")
        await until(pilot, lambda: "The last turn changed no files" in _notices(app))
        assert not any(n.startswith("checkpoints off") for n in _notices(app))
