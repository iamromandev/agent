"""`sdk.programs`: fingerprints of programs, PATH lookup on absolute entries only, reads that never follow a symlink."""

from __future__ import annotations

from pathlib import Path

import pytest
from sdk.programs import changed_since_launch, find_on_path, inside, read_nofollow, read_prefix, take_fingerprint


def test_a_program_that_changed_since_its_fingerprint_is_reported(tmp_path: Path) -> None:
    program = tmp_path / "p"
    program.write_text("one")
    fingerprint = take_fingerprint(str(program))
    assert not changed_since_launch(str(program), fingerprint)
    program.write_text("two")
    assert changed_since_launch(str(program), fingerprint)
    program.unlink()
    assert changed_since_launch(str(program), fingerprint)


def test_find_on_path_uses_absolute_entries_only(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    tool = tmp_path / "bin" / "tool"
    tool.parent.mkdir()
    tool.write_text("#!/bin/sh\n")
    tool.chmod(0o755)
    monkeypatch.setenv("PATH", f"bin:{tool.parent}")
    monkeypatch.chdir(tmp_path)
    assert find_on_path("tool") == str(tool)
    monkeypatch.setenv("PATH", "bin:")
    assert find_on_path("tool") is None


def test_reads_refuse_a_symlink_and_a_file_over_the_limit(tmp_path: Path) -> None:
    real = tmp_path / "real"
    real.write_bytes(b"abcdef")
    link = tmp_path / "link"
    link.symlink_to(real)
    assert read_nofollow(real, 6) == b"abcdef" and read_prefix(real, 3) == b"abc"
    with pytest.raises(OSError):
        read_nofollow(link)
    with pytest.raises(OSError):
        read_nofollow(real, 5)
    with pytest.raises(OSError):
        read_prefix(link, 3)


def test_inside_resolves_symlinks_on_both_sides(tmp_path: Path) -> None:
    root = tmp_path / "ws"
    root.mkdir()
    (tmp_path / "out").mkdir()
    (root / "to-out").symlink_to(tmp_path / "out")
    assert inside(root / "a", root) and not inside(root / "to-out" / "a", root)
