"""AGENT_FORMAT_TIMEOUT: default, invalid values, `.env`."""

from __future__ import annotations

from pathlib import Path

import pytest

from format_plugin.config.settings import load_timeout


@pytest.mark.parametrize(
    ("raw", "expected", "warns"),
    [(None, 10.0, False), ("2.5", 2.5, False), ("30", 30.0, False), ("abc", 10.0, True), ("0", 10.0, True), ("-1", 10.0, True), ("nan", 10.0, True), ("inf", 10.0, True)],
)
def test_the_timeout(raw: str | None, expected: float, warns: bool, workspace: Path) -> None:
    warnings: list[str] = []
    env = {} if raw is None else {"AGENT_FORMAT_TIMEOUT": raw}
    assert load_timeout(workspace, warnings.append, env) == expected
    assert warnings == (["AGENT_FORMAT_TIMEOUT must be a number greater than 0; using 10"] if warns else [])


def test_dot_env_is_read_and_the_environment_wins(workspace: Path) -> None:
    (workspace / ".env").write_text("AGENT_FORMAT_TIMEOUT=7\n")
    assert load_timeout(workspace, lambda _: None, {}) == 7.0
    assert load_timeout(workspace, lambda _: None, {"AGENT_FORMAT_TIMEOUT": "3"}) == 3.0
