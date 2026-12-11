"""Starting and stopping the daemon process: what runs in the background, how `stop` knows it is gone, and the
cleanup a signal during shutdown must not cut short."""

from __future__ import annotations

from pathlib import Path

from engine.server import serve as served


def test_stop_with_no_run_folder_creates_none(data_home: Path, tmp_path: Path) -> None:
    from engine.server.paths import _base

    assert not served.stop(tmp_path)
    assert not _base().exists()
