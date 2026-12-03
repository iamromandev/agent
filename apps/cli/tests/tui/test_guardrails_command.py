"""/guardrails: what the guardrails do in this run, with names only (R17, NFR1)."""

from __future__ import annotations

from pathlib import Path

from core.engine.guardrails.setup import Guardrails, prepare
from src.tui.widgets.transcript import NoticeEntry

from tests.tui.conftest import AppFactory, type_and_send, until

SECRET = "ghp_thisIsTheSecretValue0123456789"


def _notices(app) -> list[str]:
    return [e.text for e in app.query(NoticeEntry)]


def _guard(tmp_path: Path, global_data: dict | None = None, project_data: dict | None = None, env: dict | None = None) -> Guardrails:
    home = tmp_path / "home"
    home.mkdir(exist_ok=True)
    return prepare(tmp_path, global_data, project_data, env or {}, home=home)


async def _guardrails_text(app) -> str:
    async with app.run_test() as pilot:
        await type_and_send(pilot, "/guardrails")
        await until(pilot, lambda: any("Protected:" in n for n in _notices(app)))
        (text,) = [n for n in _notices(app) if "Protected:" in n]
    return text.removeprefix(chr(0x2139) + " ")  # the info-notice marker






async def test_guardrails_shows_both_homes_when_there_are_two(make_app: AppFactory, tmp_path: Path) -> None:
    home, other = tmp_path / "home", tmp_path / "account-home"
    home.mkdir()
    other.mkdir()
    from core.engine.guardrails import setup as guard_setup

    guard = guard_setup._build(guard_setup.GuardConfig(), home, {}, also_home=other)
    app = make_app(guard=guard)

    text = await _guardrails_text(app)

    assert f"Home folders: {home}, {other}" in text
