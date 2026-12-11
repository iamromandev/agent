"""`/providers`: the configured providers, the key variable's state and never its value (R26, AC12)."""

from __future__ import annotations

import pytest
from engine.provider.config import load_providers

from cli.tui.widgets.transcript import NoticeEntry
from tests.tui.conftest import AppFactory, type_and_send, until

SECRET = "s3cretvalue123"


def _notices(app) -> list[str]:
    return [e.text for e in app.query(NoticeEntry)]


async def test_providers_lists_the_key_state_without_the_value(make_app: AppFactory, monkeypatch: pytest.MonkeyPatch) -> None:
    # Bug caught: `/providers` is an unknown command, or the key's value reaches the transcript.
    monkeypatch.setenv("MY_LLM", SECRET)
    setup = load_providers({"providers": {"fake": {"baseURL": "http://127.0.0.1:1/v1", "apiKeyEnv": "MY_LLM"}}}, None, held=False)
    app = make_app(providers=setup)
    async with app.run_test() as pilot:
        await type_and_send(pilot, "/providers")
        await until(pilot, lambda: any("key: MY_LLM (set)" in n for n in _notices(app)))
        assert SECRET not in "\n".join(_notices(app))


async def test_providers_without_any_says_so(make_app: AppFactory) -> None:
    # Bug caught: a run with no `providers` key prints an empty notice.
    app = make_app()
    async with app.run_test() as pilot:
        await type_and_send(pilot, "/providers")
        await until(pilot, lambda: any("No providers." in n for n in _notices(app)))
