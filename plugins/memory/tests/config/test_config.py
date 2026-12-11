"""AGENT_MEMORY_SHARE: default, range, bad values, `.env`."""

from __future__ import annotations

from pathlib import Path

import pytest

from memory.config.settings import load_share


@pytest.mark.parametrize(
    ("raw", "expected", "warns"),
    [(None, 0.05, False), ("0", 0.0, False), ("0.5", 0.5, False), ("0.2", 0.2, False), ("abc", 0.05, True), ("0.9", 0.05, True), ("nan", 0.05, True), ("-0.1", 0.05, True)],
)
def test_the_share(raw: str | None, expected: float, warns: bool, workspace: Path) -> None:
    warnings: list[str] = []
    env = {} if raw is None else {"AGENT_MEMORY_SHARE": raw}
    assert load_share(workspace, warnings.append, env) == expected
    assert warnings == (["AGENT_MEMORY_SHARE must be a number from 0 to 0.5; using 0.05"] if warns else [])


def test_dot_env_is_read_and_the_environment_wins(workspace: Path) -> None:
    (workspace / ".env").write_text("AGENT_MEMORY_SHARE=0.3\n")
    assert load_share(workspace, lambda _: None, {}) == 0.3
    assert load_share(workspace, lambda _: None, {"AGENT_MEMORY_SHARE": "0.1"}) == 0.1
