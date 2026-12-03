from __future__ import annotations

from pathlib import Path

from core.engine.workflows.runs import RunIndex


def index(tmp_path: Path) -> RunIndex:
    return RunIndex(tmp_path / "data" / "agent" / "workflows" / "abc.json")












def test_latest_unfinished_skips_entries_the_caller_cannot_use(tmp_path: Path) -> None:
    runs = index(tmp_path)
    runs.record("r1", "reel", "f1", "failed")
    runs.record("r2", "reel", "f2", "running")

    latest = runs.latest_unfinished(lambda entry: entry.run != "r2")

    assert latest is not None and latest.run == "r1"
    assert runs.latest_unfinished(lambda entry: False) is None




















