"""`set_global_key`: a nested set in the global settings file that follows a dotfile symlink and never loses keys."""

from __future__ import annotations

import json
import os
import stat
from pathlib import Path

import pytest
from src.permissions.config import set_global_key


def test_a_missing_file_is_created_private(tmp_path: Path) -> None:
    # Bug caught: a first save fails because the folder or file does not exist, or leaves a world-readable file or
    # an intermediate folder with the umask's mode (only the leaf made 0700).
    path = tmp_path / "cfg" / "agent" / "settings.json"

    set_global_key(path, ("tui", "theme"), "nord")

    assert json.loads(path.read_text()) == {"tui": {"theme": "nord"}}
    assert stat.S_IMODE(path.stat().st_mode) == 0o600
    assert [stat.S_IMODE(p.stat().st_mode) for p in (tmp_path / "cfg", path.parent)] == [0o700, 0o700]


def test_other_keys_and_sibling_tui_keys_are_kept(tmp_path: Path) -> None:
    # Bug caught: the save replaces the object and drops permissions or tui.keys.
    path = tmp_path / "settings.json"
    path.write_text(json.dumps({"permissions": {"allow": ["read"]}, "tui": {"keys": {"app.mode": ["f1"]}, "theme": "old"}}))

    set_global_key(path, ("tui", "theme"), "nord")

    assert json.loads(path.read_text()) == {"permissions": {"allow": ["read"]}, "tui": {"keys": {"app.mode": ["f1"]}, "theme": "nord"}}


def test_a_symlinked_file_is_written_through_and_the_link_stays(tmp_path: Path) -> None:
    # Bug caught: the dotfiles link is replaced by a regular file (or the save is refused like a project file).
    target = tmp_path / "dotfiles" / "settings.json"
    target.parent.mkdir()
    target.write_text("{}")
    link = tmp_path / "cfg" / "settings.json"
    link.parent.mkdir()
    link.symlink_to(target)

    set_global_key(link, ("tui", "theme"), "nord")

    assert link.is_symlink()
    assert json.loads(target.read_text()) == {"tui": {"theme": "nord"}}


def test_a_dangling_link_is_an_error(tmp_path: Path) -> None:
    # Bug caught: a dangling link silently becomes a regular file somewhere else.
    link = tmp_path / "settings.json"
    link.symlink_to(tmp_path / "nowhere" / "settings.json")

    with pytest.raises(OSError):
        set_global_key(link, ("tui", "theme"), "nord")


def test_a_dangling_link_on_the_folder_path_is_an_error(tmp_path: Path) -> None:
    # Bug caught: a dangling `~/.config` link makes the save create folders (and the file) at the link's target.
    (tmp_path / "cfg").symlink_to(tmp_path / "elsewhere")
    path = tmp_path / "cfg" / "agent" / "settings.json"

    with pytest.raises(OSError):
        set_global_key(path, ("tui", "theme"), "nord")

    assert not (tmp_path / "elsewhere").exists()


@pytest.mark.parametrize("content", [b"[1]", b'{"tui": "x"}', b"{not json"])
def test_a_file_it_cannot_understand_is_left_alone(tmp_path: Path, content: bytes) -> None:
    # Bug caught: a hand-edited file is overwritten.
    path = tmp_path / "settings.json"
    path.write_bytes(content)

    with pytest.raises(ValueError):
        set_global_key(path, ("tui", "theme"), "nord")

    assert path.read_bytes() == content


def test_a_read_only_file_is_an_error(tmp_path: Path) -> None:
    # Bug caught: the atomic replace silently succeeds over a file the user made read-only.
    path = tmp_path / "settings.json"
    path.write_text("{}")
    path.chmod(0o400)
    if os.access(path, os.W_OK):
        pytest.skip("running as a user that ignores permissions")

    with pytest.raises(OSError):
        set_global_key(path, ("tui", "theme"), "nord")

    assert path.read_text() == "{}"
