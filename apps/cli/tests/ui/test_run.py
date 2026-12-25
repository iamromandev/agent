from __future__ import annotations

from collections.abc import Awaitable, Callable
from pathlib import Path
from typing import Any

import pytest
from engine.client import OllamaClient
from engine.config.settings import get_settings
from engine.terminal import manager as terminal_manager
from engine.terminal.manager import TerminalManager

import src.ui
import src.ui.app as tui_app
from src.ui.app import AgentApp


@pytest.fixture(autouse=True)
def ollama(monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
    """Ollama as `run` sees it at launch: `tags` entries and `show` bodies by name (the network is blocked)."""
    entries: list[dict] = []
    answers: dict[str, Any] = {"show": {}, "tags": entries}

    async def tags(self: OllamaClient) -> list[dict]:
        return entries

    async def show(self: OllamaClient, name: str, timeout: float) -> dict:
        return answers["show"].get(name, {})

    monkeypatch.setattr(OllamaClient, "tags", tags)
    monkeypatch.setattr(OllamaClient, "show", show)
    return answers


def _run_app(monkeypatch: pytest.MonkeyPatch, workspace: Path, **kwargs: object) -> AgentApp:
    ran: list[AgentApp] = []
    monkeypatch.setattr(AgentApp, "run", lambda self, **_: ran.append(self))
    src.ui.run(workspace, **kwargs)  # ty: ignore[invalid-argument-type]
    (app,) = ran
    return app


class _Wired:
    """What `run` hands to AgentApp, and the order in which quitting closes things."""

    def __init__(self) -> None:
        self.on_close: Callable[[], Awaitable[None]] | None = None
        self.manager: TerminalManager | None = None
        self.order: list[str] = []


@pytest.fixture
def wired(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> _Wired:
    seen = _Wired()

    class SpyManager(TerminalManager):
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            super().__init__(*args, grace=0.3, **kwargs)
            seen.manager = self

        async def close_all(self) -> None:
            seen.order.append("terminals")
            await super().close_all()

    class FakeApp:
        return_code = None

        def __init__(self, *args: Any, on_close: Callable[[], Awaitable[None]] | None = None, **kwargs: Any) -> None:
            seen.on_close = on_close

        def run(self, **_: object) -> None:
            pass

    async def aclose(self: OllamaClient) -> None:
        seen.order.append("client")

    monkeypatch.setattr(terminal_manager, "TerminalManager", SpyManager)
    monkeypatch.setattr(tui_app, "AgentApp", FakeApp)
    monkeypatch.setattr(OllamaClient, "aclose", aclose)
    src.ui.run(tmp_path)
    seen.order.clear()  # the launch's own probe client was closed during `run`; the tests look at the quit order
    return seen


def test_run_builds_one_guard_from_both_settings_files_and_shares_it(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    config = tmp_path / "config"
    (config / "agent").mkdir(parents=True)
    (config / "agent" / "settings.json").write_text('{"guardrails": {"keepEnv": ["KEPT_TOKEN"], "protected": ["*.vault"]}}')
    workspace = tmp_path / "ws"
    (workspace / ".agent").mkdir(parents=True)
    (workspace / ".agent" / "settings.json").write_text('{"guardrails": {"sandbox": {"enabled": false}, "protected": ["p/**"]}}')
    monkeypatch.setenv("XDG_CONFIG_HOME", str(config))
    monkeypatch.setenv("GITHUB_TOKEN", "ghp_agentsecret1234")
    monkeypatch.setenv("KEPT_TOKEN", "kept-value-1")
    get_settings.cache_clear()

    try:
        app = _run_app(monkeypatch, workspace)
    finally:
        get_settings.cache_clear()

    guard = app.guard
    assert app.agent.ctx.guard is guard
    assert app.terminals is not None
    assert app.terminals._guard is guard
    assert "ask_user" in [t.name for t in app.agent.all_tools()]  # the local app can show the question
    assert app.questions is not None
    assert "GITHUB_TOKEN" in guard.removed_env
    assert "KEPT_TOKEN" not in guard.removed_env
    assert guard.paths.extra_count == 2
    (warning,) = [w for w in app._permission_warnings if "guardrails" in w]
    assert "guardrails.sandbox is no longer supported and is ignored" in warning
    assert "ghp_agentsecret1234" not in " ".join(app._permission_warnings)


@pytest.mark.parametrize("shared", [False, True], ids=["local", "shared"])
def test_the_saved_prompts_are_redacted_with_this_runs_secrets(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, shared: bool
) -> None:
    # Bug caught: a mode saves prompts in memory only, or with a redactor that knows no environment secret (NFR1).
    import json

    from engine.permissions.config import global_settings_path
    from engine.server import serve

    from src.ui.history import history_path

    monkeypatch.setattr(serve, "ensure_daemon", lambda *_: tmp_path / "socket")
    settings = global_settings_path()
    settings.parent.mkdir(parents=True, exist_ok=True)
    provider = {"baseURL": "https://example.invalid/v1", "apiKeyEnv": "CORP_LOGIN"}
    settings.write_text(json.dumps({"providers": {"corp": provider}}))
    monkeypatch.setenv("MY_API_TOKEN", "planted-token-value-42")
    monkeypatch.setenv("CORP_LOGIN", "planted-provider-value-43")

    app = _run_app(monkeypatch, tmp_path, shared=shared)
    app.prompts.add("try planted-token-value-42 and planted-provider-value-43")
    app.prompts.close()

    saved = history_path(tmp_path.resolve()).read_text()
    assert "planted" not in saved and "try " in saved
