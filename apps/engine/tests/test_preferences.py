"""`save_theme`: the global settings write is the agent's own, so the config watch does not react to it."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from engine.configwatch import Change, ConfigWatch, WatchedSet
from engine.preferences import save_theme


def _env(tmp_path: Path) -> dict[str, str]:
    return {"XDG_CONFIG_HOME": str(tmp_path / "config"), "XDG_DATA_HOME": str(tmp_path / "data")}


def _setup(tmp_path: Path) -> tuple[ConfigWatch, list[Change], Path]:
    ws = tmp_path / "ws"
    (ws / ".agent").mkdir(parents=True)
    path = tmp_path / "config" / "agent" / "settings.json"
    path.parent.mkdir(parents=True)
    path.write_text(json.dumps({"permissions": {"allow": ["read"]}}))
    seen: list[Change] = []
    watch = ConfigWatch(WatchedSet.for_run(ws, _env(tmp_path), tmp_path / "home"), seen.append)
    return watch, seen, path


@pytest.mark.parametrize("name", ["[red]"])
def test_a_bad_name_is_refused_and_nothing_is_written(tmp_path: Path, name: str) -> None:
    # Bug caught: an arbitrary string from a client is written into the user's settings.
    watch, _, path = _setup(tmp_path)
    before = path.read_bytes()

    with pytest.raises(ValueError):
        save_theme(name, watch=watch, path=path)

    assert path.read_bytes() == before
