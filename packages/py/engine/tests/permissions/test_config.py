"""Settings files: where they are, how they are read (a bad file is an error value, never an exception)."""

from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path

import pytest

from engine.fileio import MAX_FILE_BYTES
from engine.permissions.config import Verify, add_allow, set_global_key, set_top_key

WRITERS: dict[str, Callable[[Path, Verify], object]] = {
    "add_allow": lambda path, verify: add_allow(path, "read", verify),
    "set_top_key": lambda path, verify: set_top_key(path, "model", "m", verify),
    "set_global_key": lambda path, verify: set_global_key(path, ("tui", "theme"), "nord", verify),
}


def test_a_writer_asks_about_what_it_read_before_it_makes_or_writes_anything(tmp_path: Path) -> None:
    # Bug caught (AC8): the refusal comes after the write (or after the folders were made), or isn't asked for when the
    # rule or key is already in a file somebody changed.
    asked: list[bytes | None] = []

    def refuse(content: bytes | None) -> None:
        asked.append(content)
        raise OSError("not accepted")

    there = json.dumps({"permissions": {"allow": ["read"]}, "model": "m", "tui": {"theme": "nord"}}).encode()
    for name, write in WRITERS.items():
        asked.clear()
        path = tmp_path / name / "agent" / "settings.json"
        with pytest.raises(OSError, match="not accepted"):
            write(path, refuse)
        assert not (tmp_path / name).exists(), name
        path.parent.mkdir(parents=True)
        for raw in (b"{}", there):
            path.write_bytes(raw)
            with pytest.raises(OSError, match="not accepted"):
                write(path, refuse)
            assert path.read_bytes() == raw and list(path.parent.iterdir()) == [path], name
        assert asked == [None, b"{}", there], name


def test_a_write_that_would_grow_the_file_past_what_is_read_is_refused(tmp_path: Path) -> None:
    # Bug caught: a save the next launch can't read, and that the watch can't compare, so it reports the agent's own.
    path = tmp_path / "settings.json"
    raw = json.dumps({"x": "a" * (MAX_FILE_BYTES - 20)}).encode()
    path.write_bytes(raw)
    with pytest.raises(ValueError, match="larger than"):
        set_top_key(path, "model", "a-model-name")
    assert path.read_bytes() == raw and list(tmp_path.iterdir()) == [path]


@pytest.mark.parametrize("content", [b"[1]"])
def test_set_top_key_never_overwrites_a_file_it_cannot_understand(tmp_path: Path, content: bytes) -> None:
    path = tmp_path / "s.json"
    path.write_bytes(content)

    with pytest.raises(ValueError):
        set_top_key(path, "model", "m")

    assert path.read_bytes() == content
