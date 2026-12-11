from __future__ import annotations

from pathlib import Path

import pytest

from engine.commands.loader import (
    load_commands,
)

BUILTINS = {"help", "new"}


@pytest.fixture
def dirs(tmp_path: Path) -> tuple[Path, Path, dict[str, str]]:
    glob = tmp_path / "cfg" / "agent" / "commands"
    proj = tmp_path / "ws" / ".agent" / "commands"
    glob.mkdir(parents=True)
    proj.mkdir(parents=True)
    return glob, proj, {"XDG_CONFIG_HOME": str(tmp_path / "cfg")}


def load(dirs: tuple[Path, Path, dict[str, str]], builtins=BUILTINS):
    return load_commands(dirs[1].parent.parent, builtins, dirs[2])


def test_project_symlink_file_refused_global_followed(dirs, tmp_path: Path) -> None:
    glob, proj, _ = dirs
    target = tmp_path / "t.md"
    target.write_text("t")
    (proj / "p.md").symlink_to(target)
    (glob / "g.md").symlink_to(target)
    result = load(dirs)
    assert list(result.by_name) == ["g"]
    assert len(result.warnings) == 1 and "symlink" in result.warnings[0]
