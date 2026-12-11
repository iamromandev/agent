"""`write_export`: refusals and an atomic, whole write."""

from __future__ import annotations

import os
from pathlib import Path

import pytest

from engine.export.write import ExportWriteError, write_export


def never(_: Path) -> bool:
    return False


def test_an_existing_file_is_refused_without_force_and_left_alone(tmp_path: Path) -> None:
    # Bug caught: an export silently overwrites a user's file.
    target = tmp_path / "out.md"
    target.write_text("mine")
    with pytest.raises(ExportWriteError, match="exists \\(use --force to overwrite\\)"):
        write_export(target, "new", force=False, is_protected=never)
    assert target.read_text() == "mine"
    assert sorted(p.name for p in tmp_path.iterdir()) == ["out.md"]


def test_a_symlink_is_refused_even_with_force(tmp_path: Path) -> None:
    # Bug caught: --force writes through a link to a file elsewhere.
    elsewhere = tmp_path / "elsewhere"
    elsewhere.write_text("keep")
    link = tmp_path / "link.md"
    os.symlink(elsewhere, link)
    with pytest.raises(ExportWriteError, match="is not a regular file"):
        write_export(link, "x", force=True, is_protected=never)
    assert elsewhere.read_text() == "keep"


def test_a_protected_path_and_a_missing_folder_are_refused(tmp_path: Path) -> None:
    # Bug caught: an export is written over .env, or into a folder that is created on the way.
    env = tmp_path / ".env"
    with pytest.raises(ExportWriteError, match="is a protected path"):
        write_export(env, "x", force=True, is_protected=lambda p: p.name == ".env")
    assert not env.exists()
    with pytest.raises(ExportWriteError, match="does not exist"):
        write_export(tmp_path / "nope" / "o.md", "x", force=False, is_protected=never)
    assert not (tmp_path / "nope").exists()
