"""The web plugin's settings: the process environment, then `.env` in the launch folder."""

from __future__ import annotations

from pathlib import Path

import pytest

from web.config.settings import load


def _load(root: Path, env: dict[str, str]) -> tuple[tuple[float, int, str | None], list[str]]:
    warnings: list[str] = []
    s = load(root, warnings.append, env)
    return (s.fetch_timeout, s.fetch_max_bytes, s.search_url), warnings


def test_defaults(tmp_path: Path) -> None:
    assert _load(tmp_path, {}) == ((15.0, 2_000_000, None), [])


def test_values_from_the_environment_and_a_blank_url_is_unset(tmp_path: Path) -> None:
    env = {"AGENT_FETCH_TIMEOUT": "3.5", "AGENT_FETCH_MAX_BYTES": "99", "AGENT_SEARCH_URL": "  http://localhost:8888 "}
    assert _load(tmp_path, env) == ((3.5, 99, "http://localhost:8888"), [])
    assert _load(tmp_path, {"AGENT_SEARCH_URL": "   "}) == ((15.0, 2_000_000, None), [])


def test_values_from_the_env_file(tmp_path: Path) -> None:
    (tmp_path / ".env").write_text("AGENT_FETCH_TIMEOUT=7\nAGENT_SEARCH_URL=https://s.example/\n")
    assert _load(tmp_path, {}) == ((7.0, 2_000_000, "https://s.example/"), [])


@pytest.mark.parametrize("value", ["0", "-1", "abc", "nan", "inf"])
def test_a_bad_timeout_warns_and_uses_the_default(tmp_path: Path, value: str) -> None:
    result, warnings = _load(tmp_path, {"AGENT_FETCH_TIMEOUT": value})
    assert result[0] == 15.0
    assert warnings == ["AGENT_FETCH_TIMEOUT must be a number greater than 0; using 15"]


@pytest.mark.parametrize("value", ["0", "-5", "1.5", "x"])
def test_bad_max_bytes_warns_and_uses_the_default(tmp_path: Path, value: str) -> None:
    result, warnings = _load(tmp_path, {"AGENT_FETCH_MAX_BYTES": value})
    assert result[1] == 2_000_000
    assert warnings == ["AGENT_FETCH_MAX_BYTES must be a whole number greater than 0; using 2000000"]


@pytest.mark.parametrize(
    ("value", "shown"),
    [
        ("searx.local:8888", "searx.local:8888"),
        ("ftp://u:p@h.example:21/x?q=1#f", "ftp://h.example:21/x"),
        ("http:///path", "http:///path"),
    ],
)
def test_a_bad_search_url_warns_and_turns_search_off(tmp_path: Path, value: str, shown: str) -> None:
    result, warnings = _load(tmp_path, {"AGENT_SEARCH_URL": value})
    assert result[2] is None
    assert warnings == [f"AGENT_SEARCH_URL must be an http(s) URL with a host; web_search is off ({shown})"]
