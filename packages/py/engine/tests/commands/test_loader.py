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


def test_commands_named_after_the_removed_plugin_commands_load(dirs) -> None:
    # Bug caught: `workflow` and `plugins` staying reserved after the plugin system was removed, so a
    # user's own `/workflow` command is skipped with a clash warning.
    from engine.commands.builtins import BUILTINS as REAL

    glob, _, _ = dirs
    for name in ("workflow", "plugins"):
        (glob / f"{name}.md").write_text(f"run {name}")
    result = load(dirs, REAL)
    assert sorted(result.by_name) == ["plugins", "workflow"] and result.warnings == ()
