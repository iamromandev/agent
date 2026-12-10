"""`write_export`: refusals and an atomic, whole write."""

from __future__ import annotations

import errno
import os
from pathlib import Path

import pytest
from src.export.write import ExportWriteError, write_export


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


def test_the_app_wording_is_used_when_force_is_none(tmp_path: Path) -> None:
    # Bug caught: /export tells the user about a --force flag it does not have.
    target = tmp_path / "out.md"
    target.write_text("mine")
    with pytest.raises(ExportWriteError, match="exists; choose another path"):
        write_export(target, "new", force=None, is_protected=never)


def test_force_replaces_the_file_whole_with_mode_0600(tmp_path: Path) -> None:
    # Bug caught: --force writes in place (half-written on a crash) or leaves a loose mode.
    target = tmp_path / "out.md"
    target.write_text("old")
    write_export(target, "new é", force=True, is_protected=never)
    assert target.read_text(encoding="utf-8") == "new é"
    assert target.stat().st_mode & 0o777 == 0o600
    assert [p.name for p in tmp_path.iterdir()] == ["out.md"]


def test_a_new_file_is_written(tmp_path: Path) -> None:
    # Bug caught: the no-force path (link, then unlink the temp) leaves the temp file or no file.
    write_export(tmp_path / "n.json", "{}", force=False, is_protected=never)
    assert [p.name for p in tmp_path.iterdir()] == ["n.json"]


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


def test_no_temp_file_is_left_when_the_write_fails(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # Bug caught: a failed rename leaves .tmp debris in the user's folder.
    def boom(*_: object) -> None:
        raise OSError(28, "No space left on device")

    monkeypatch.setattr(os, "replace", boom)
    monkeypatch.setattr(os, "link", boom)
    with pytest.raises(ExportWriteError, match="No space left"):
        write_export(tmp_path / "o.md", "x", force=True, is_protected=never)
    with pytest.raises(ExportWriteError):
        write_export(tmp_path / "o.md", "x", force=False, is_protected=never)
    assert list(tmp_path.iterdir()) == []


@pytest.mark.parametrize("code", [errno.EPERM, errno.ENOTSUP, errno.EXDEV, errno.EMLINK])
def test_without_hard_links_a_new_file_is_still_written_and_an_existing_one_never_replaced(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, code: int
) -> None:
    # Bug caught: on a filesystem without hard links (FAT, some network mounts) every plain export fails.
    def no_link(src: object, dst: object, **kw: object) -> None:
        raise OSError(code, os.strerror(code))

    monkeypatch.setattr(os, "link", no_link)
    target = tmp_path / "out.md"
    write_export(target, "hello", force=False, is_protected=never)
    assert target.read_text() == "hello" and (target.stat().st_mode & 0o777) == 0o600
    assert [p.name for p in tmp_path.iterdir()] == ["out.md"]
    with pytest.raises(ExportWriteError, match="exists"):
        write_export(target, "other", force=False, is_protected=never)
    assert target.read_text() == "hello"
