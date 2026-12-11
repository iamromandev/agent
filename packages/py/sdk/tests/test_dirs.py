"""`data_dir` and `config_dir`: the agent's folders, decided by the process environment only."""

from __future__ import annotations

from pathlib import Path

import pytest

from sdk.dirs import config_dir, data_dir


def test_data_dir_uses_an_absolute_xdg_data_home(tmp_path: Path) -> None:
    assert data_dir({"XDG_DATA_HOME": str(tmp_path)}) == tmp_path / "agent"


@pytest.mark.parametrize("env", [{}, {"XDG_DATA_HOME": ""}, {"XDG_DATA_HOME": "relative/dir"}])
def test_data_dir_falls_back_to_home_when_xdg_is_unset_or_relative(env: dict[str, str]) -> None:
    assert data_dir(env) == Path.home() / ".local" / "share" / "agent"


def test_config_dir_uses_an_absolute_xdg_config_home(tmp_path: Path) -> None:
    assert config_dir({"XDG_CONFIG_HOME": str(tmp_path)}) == tmp_path / "agent"


@pytest.mark.parametrize("env", [{}, {"XDG_CONFIG_HOME": "relative/dir"}])
def test_config_dir_falls_back_to_home_when_xdg_is_unset_or_relative(env: dict[str, str]) -> None:
    assert config_dir(env) == Path.home() / ".config" / "agent"
