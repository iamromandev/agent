from __future__ import annotations

import subprocess
from pathlib import Path

from core.engine.tools.listing import list_files


def _git_init(root: Path) -> None:
    subprocess.run(["git", "init", "-q"], cwd=root, check=True)


def test_git_listing_skips_tracked_files_deleted_from_disk(tmp_path: Path) -> None:
    root = tmp_path.resolve()
    (root / "a.txt").write_text("a")
    (root / "b.txt").write_text("b")
    _git_init(root)
    subprocess.run(["git", "add", "."], cwd=root, check=True)
    (root / "a.txt").unlink()

    assert list_files(root) == [root / "b.txt"]
