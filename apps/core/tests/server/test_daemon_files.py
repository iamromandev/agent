"""The daemon's files: a private run folder, a 0600 socket, one daemon per workspace (AC3, NFR1)."""

from __future__ import annotations

import os
import stat
from pathlib import Path

from core.server.paths import log_path, pid_path, run_dir, socket_path


def _mode(path: Path) -> int:
    return stat.S_IMODE(os.lstat(path).st_mode)


def test_the_run_folder_is_made_private_and_holds_the_files(data_home: Path, tmp_path: Path) -> None:
    folder = run_dir()
    assert folder == data_home / "agent" / "run" and _mode(folder) == 0o700
    ws = tmp_path / "ws"
    for path in (socket_path(ws), pid_path(ws), log_path(ws)):
        assert path.parent == folder
    assert socket_path(ws).name.endswith(".sock") and len(socket_path(ws).stem) == 16
    assert socket_path(tmp_path / "other") != socket_path(ws)












