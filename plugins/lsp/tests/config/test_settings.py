"""The plugin's own settings: defaults, values from the environment and `.env`, and warnings for invalid ones."""

from __future__ import annotations

from pathlib import Path

import pytest

from lsp_plugin.config.settings import load_settings


def test_defaults_when_nothing_is_set(workspace: Path) -> None:
    warnings: list[str] = []
    assert load_settings(workspace, warnings.append) == (3.0, 10.0, 20) and warnings == []


def test_values_come_from_the_environment_then_dot_env(workspace: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    (workspace / ".env").write_text("AGENT_LSP_WAIT=7\nAGENT_LSP_MAX_DIAGNOSTICS=5\n")
    monkeypatch.setenv("AGENT_LSP_START_WAIT", "2.5")
    assert load_settings(workspace, [].append) == (7.0, 2.5, 5)


@pytest.mark.parametrize(
    ("line", "message"),
    [
        ("AGENT_LSP_WAIT=abc", "AGENT_LSP_WAIT must be a number greater than 0; using 3"),
        ("AGENT_LSP_WAIT=0", "AGENT_LSP_WAIT must be a number greater than 0; using 3"),
        ("AGENT_LSP_START_WAIT=nan", "AGENT_LSP_START_WAIT must be a number greater than 0; using 10"),
        ("AGENT_LSP_MAX_DIAGNOSTICS=2.5", "AGENT_LSP_MAX_DIAGNOSTICS must be a whole number greater than 0; using 20"),
        ("AGENT_LSP_MAX_DIAGNOSTICS=-1", "AGENT_LSP_MAX_DIAGNOSTICS must be a whole number greater than 0; using 20"),
    ],
)
def test_an_invalid_value_warns_and_uses_the_default(workspace: Path, line: str, message: str) -> None:
    (workspace / ".env").write_text(line + "\n")
    warnings: list[str] = []
    assert load_settings(workspace, warnings.append) == (3.0, 10.0, 20)
    assert warnings == [message]
