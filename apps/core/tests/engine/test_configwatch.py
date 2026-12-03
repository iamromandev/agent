"""The config watch: a stat-first fingerprint of the agent's own files and the baseline logic around it."""

from __future__ import annotations

import json
import os
from pathlib import Path

import pytest
from core.engine import configwatch
from core.engine.configwatch import (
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


def _store(tmp_path: Path) -> Path:
    data = tmp_path / "data" / "agent"
    data.mkdir(parents=True, exist_ok=True)
    return data / "permission-trust.json"
































def test_for_run_also_watches_both_workflow_folders(ws: Path, env: dict[str, str], tmp_path: Path) -> None:
    roots = set(WatchedSet.for_run(ws, env, tmp_path / "home").roots)

    assert (ws / ".agent" / "workflows", "project", True) in roots
    assert (tmp_path / "config" / "agent" / "workflows", "global", True) in roots






























def test_past_the_hash_budget_a_file_whose_stat_changed_counts_as_changed(
    ws: Path, env: dict[str, str], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    commands = ws / ".agent" / "commands"
    commands.mkdir()
    for name in ("a.md", "b.md"):
        (commands / name).write_text("x" * 100)
    watch, _ = _watch(ws, env, tmp_path)
    monkeypatch.setattr(configwatch, "MAX_CHECK_HASH_BYTES", 150)

    for name in ("a.md", "b.md"):
        os.utime(commands / name, ns=(5, 5))  # same bytes: only the stat moved
    change = watch.check(Cause.background())

    assert change is not None and len(change.paths) == 1  # one was hashed (same bytes), the other could not be






# --- the MCP OAuth store: only the entries of this workspace's servers count ---






