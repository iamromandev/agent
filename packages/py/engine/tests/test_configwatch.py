"""The config watch: a stat-first fingerprint of the agent's own files and the baseline logic around it."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from engine.configwatch import (
    Cause,
    Change,
    ConfigWatch,
    WatchedSet,
)


@pytest.fixture
def env(tmp_path: Path) -> dict[str, str]:
    return {"XDG_CONFIG_HOME": str(tmp_path / "config"), "XDG_DATA_HOME": str(tmp_path / "data")}


@pytest.fixture
def ws(tmp_path: Path) -> Path:
    root = tmp_path / "ws"
    (root / ".agent").mkdir(parents=True)
    return root


def _watch(ws: Path, env: dict[str, str], tmp_path: Path) -> tuple[ConfigWatch, list[Change]]:
    seen: list[Change] = []
    watched = WatchedSet.for_run(ws, env, tmp_path / "home")
    return ConfigWatch(watched, seen.append), seen


def test_a_trust_store_or_marker_change_has_its_own_area(ws: Path, env: dict[str, str], tmp_path: Path) -> None:
    data = tmp_path / "data" / "agent"
    data.mkdir(parents=True)
    watch, seen = _watch(ws, env, tmp_path)

    (data / "permission-trust.json").write_text(json.dumps({str(ws): "abc"}))
    (data / "config-changed.json").write_text("{}")
    watch.check(Cause.background())

    assert seen[0].areas == frozenset({"trust", "marker"})


# --- plugin folders ----------------------------------------------------------------------------------------------


def test_overlapping_plugin_folder_is_refused(ws: Path, env: dict[str, str], tmp_path: Path) -> None:
    # Bug caught: a plugin folder inside (or around) the agent's config being watched under the plugin area, which
    # would hide project/global changes from the trust reaction.
    watch, _ = _watch(ws, env, tmp_path)
    inside = ws / ".agent" / "skills" / "mine"
    around = ws / ".agent"

    warnings = watch.add_roots("p", [inside, around])

    assert len(warnings) == 2 and all(w.startswith("plugin p: watched folder ") and w.endswith("overlaps the agent's config; not watched") for w in warnings)
    assert watch.watched.owners == {}
