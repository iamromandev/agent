"""`set_global_key`: a nested set in the global settings file that follows a dotfile symlink and never loses keys."""

from __future__ import annotations

import json
import os
from pathlib import Path

import pytest

from engine.permissions.config import set_global_key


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


def test_a_file_it_cannot_understand_or_write_is_left_alone_and_a_dangling_link_is_an_error(tmp_path: Path) -> None:
    # Bug caught: a hand-edited file is overwritten, a dangling link becomes a regular file somewhere else, or a
    # dangling `~/.config` link makes the save create folders at its target.
    for i, content in enumerate((b"[1]", b'{"tui": "x"}', b"{not json")):
        path = tmp_path / f"s{i}.json"
        path.write_bytes(content)
        with pytest.raises(ValueError):
            set_global_key(path, ("tui", "theme"), "nord")
        assert path.read_bytes() == content, content

    link = tmp_path / "settings.json"
    link.symlink_to(tmp_path / "nowhere" / "settings.json")
    with pytest.raises(OSError):
        set_global_key(link, ("tui", "theme"), "nord")

    (tmp_path / "cfg").symlink_to(tmp_path / "elsewhere")
    with pytest.raises(OSError):
        set_global_key(tmp_path / "cfg" / "agent" / "settings.json", ("tui", "theme"), "nord")
    assert not (tmp_path / "elsewhere").exists()

    ro = tmp_path / "ro.json"
    ro.write_text("{}")
    ro.chmod(0o400)
    if not os.access(ro, os.W_OK):
        with pytest.raises(OSError):
            set_global_key(ro, ("tui", "theme"), "nord")
        assert ro.read_text() == "{}"
