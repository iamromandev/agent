"""The prompt history and its file: restart, folders, two writers, secrets, modes, damage and failures."""

from __future__ import annotations

import fcntl
import json
import os
import stat
from pathlib import Path

import pytest
from engine.configguard import GlobalMarker
from sdk.guardrails.redact import Redactor

from src.ui import _shared_redact
from src.ui import history as history_module
from src.ui.history import KEEP, MAX_BYTES, PromptHistory, history_path

TOKEN = "s3cr3t-planted-value-123456"


def _redact(text: str) -> str:
    return Redactor({"MY_TOKEN": TOKEN}).redact(text)[0]


def _saved(path: Path | None, *texts: str, redact=_redact) -> list[str]:
    """Add `texts` as one run of the app; returns the problems it reported."""
    problems: list[str] = []
    history = PromptHistory(path, redact)
    history.on_problem = problems.append
    for text in texts:
        history.add(text)
    history.close()
    return problems


def _entries(history: PromptHistory) -> list[str]:
    """Everything that can be recalled, oldest first."""
    found: list[str] = []
    while (text := history.older("")) is not None:
        found.append(text)
    history.stop()
    return found[::-1]


def _loaded(path: Path) -> list[str]:
    history = PromptHistory(path, _redact)
    history.load()
    return _entries(history)


def _line(text: str) -> str:
    return json.dumps({"v": 1, "at": "2026-01-01T00:00:00+00:00", "text": text}) + "\n"


def test_a_folder_keeps_its_newest_prompts_over_a_restart_and_trims_its_file(tmp_path: Path) -> None:
    # Bug caught: nothing survives a restart, folders share one file, or the file grows without bound (AC6).
    here, there = history_path(tmp_path / "a"), history_path(tmp_path / "b")
    assert here != there and here.name == "prompts.history"

    _saved(here, *(f"p{n}" for n in range(2 * KEEP + 1)))

    assert _loaded(here) == [f"p{n}" for n in range(KEEP + 1, 2 * KEEP + 1)]
    assert len(here.read_text().splitlines()) == KEEP
    assert _loaded(there) == []

    long = [f"{n} " + "я" * 8000 for n in range(KEEP)]  # within MAX_BYTES, three times that once escaped
    _saved(there, *long)
    assert _loaded(there) == long


def test_a_trim_that_cannot_write_loses_nothing(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # Bug caught: the file is emptied before the kept lines are written, so a full disk loses every prompt (NFR3).
    path = tmp_path / "prompts.history"
    before = "".join(_line(f"p{n}") for n in range(2 * KEEP + 1))
    path.write_text(before)

    def full(*args: object) -> int:
        raise OSError(28, "No space left on device")

    history = PromptHistory(path, _redact)
    with monkeypatch.context() as broken:
        broken.setattr(os, "write", full)
        broken.setattr(os, "pwrite", full)
        history.load()

    assert _entries(history) == [f"p{n}" for n in range(KEEP + 1, 2 * KEEP + 1)]
    assert path.read_text() == before


def test_a_trim_keeps_the_newest_lines_of_another_version_and_drops_broken_ones(tmp_path: Path) -> None:
    # Bug caught: an older agent's trim deletes what a newer one saved, or such lines pile up for ever.
    path = tmp_path / "prompts.history"
    future = [json.dumps({"v": 2, "n": n}) + "\n" for n in range(KEEP + 1)]
    mine = [_line(f"p{n}") for n in range(KEEP + 1)]
    path.write_text("".join(future[:-1]) + 'nope\n[1]\n{"v":1,"text":5}\n' + "".join(mine) + future[-1])

    assert _loaded(path) == [f"p{n}" for n in range(1, KEEP + 1)]
    assert path.read_text() == "".join(future[1:-1] + mine[1:] + future[-1:])


def test_two_apps_in_one_folder_lose_nothing(tmp_path: Path) -> None:
    # Bug caught: one app's write overwrites the other's (AC7).
    path = tmp_path / "h" / "prompts.history"
    first, second = PromptHistory(path, str), PromptHistory(path, str)
    for n in range(50):
        first.add(f"a{n}")
        second.add(f"b{n}")
    first.close()
    second.close()

    assert sorted(_loaded(path)) == sorted([f"a{n}" for n in range(50)] + [f"b{n}" for n in range(50)])

    # loaded only after a prompt was sent: the file's entries go first, and that prompt is not doubled
    path = tmp_path / "late.history"
    _saved(path, "old")
    history = PromptHistory(path, _redact)
    history.add(f"new {TOKEN}")
    history.close()

    history.load()

    assert _entries(history) == ["old", f"new {TOKEN}"]


def test_a_secret_is_recalled_in_this_run_but_never_written(tmp_path: Path) -> None:
    # Bug caught: the prompt is saved before (or without) redaction (NFR1).
    path = tmp_path / "prompts.history"
    history = PromptHistory(path, _redact)
    history.add(f"use {TOKEN} now")
    assert history.older("") == f"use {TOKEN} now"
    history.close()

    assert TOKEN not in path.read_text()
    (again,) = _loaded(path)
    assert TOKEN not in again and again.startswith("use ")

    # when redaction fails nothing is saved, and one problem is reported
    path = tmp_path / "broken.history"

    def broken(text: str) -> str:
        raise RuntimeError(f"cannot redact {text}")

    problems = _saved(path, f"one {TOKEN}", "two", redact=broken)

    assert not path.exists()
    assert len(problems) == 1 and TOKEN not in problems[0]


def test_the_shared_redactor_redacts_or_saves_nothing(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # Bug caught: `--shared` writes prompts as typed when its guard cannot be built (NFR1).
    monkeypatch.setenv("MY_TOKEN", TOKEN)
    assert TOKEN not in _shared_redact(tmp_path)(f"use {TOKEN}")

    def broken(self: GlobalMarker, path: Path) -> None:
        raise ValueError(f"cannot read {TOKEN}")

    monkeypatch.setattr(GlobalMarker, "__init__", broken)
    redact = _shared_redact(tmp_path)
    for text in ("one", "two"):
        with pytest.raises(RuntimeError, match="no redactor"):
            redact(text)
    path = tmp_path / "prompts.history"
    problems = _saved(path, f"use {TOKEN}", redact=redact)

    assert not path.exists()
    assert len(problems) == 1 and TOKEN not in problems[0]


def test_the_file_is_private_and_a_symlink_is_neither_read_nor_written(tmp_path: Path) -> None:
    # Bug caught: other users can read prompts, or a planted link redirects them (NFR2).
    path = tmp_path / "data" / "ws" / "prompts.history"
    _saved(path, "one")
    assert stat.S_IMODE(path.stat().st_mode) == 0o600
    assert stat.S_IMODE(path.parent.stat().st_mode) == 0o700
    path.chmod(0o644)
    _saved(path, "two")
    assert stat.S_IMODE(path.stat().st_mode) == 0o600

    target = tmp_path / "target"
    target.write_text(_line("theirs"))
    path.unlink()
    path.symlink_to(target)

    problems = _saved(path, "three", "four")

    assert target.read_text() == _line("theirs") and len(problems) == 1
    assert _loaded(path) == []


def test_bad_lines_are_skipped_and_a_cut_tail_does_not_swallow_the_next_entry(tmp_path: Path) -> None:
    # Bug caught: one damaged line stops the load, or the next append is glued to it (NFR3).
    path = tmp_path / "prompts.history"
    bad = 'nope\n[1]\n{"v":2,"text":"future"}\n{"v":1,"text":5}\n\xff\n' + "[" * 100_000 + "\n"
    path.write_bytes((_line("good") + bad + '{"v":1,"te').encode("latin-1"))

    _saved(path, "after")

    assert _loaded(path) == ["good", "after"]


def test_a_locked_file_is_neither_written_nor_trimmed(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # Bug caught: an append or a trim goes ahead while another app holds the lock, or waits for ever.
    monkeypatch.setattr(history_module, "LOCK_WAIT", 0.05)
    path = tmp_path / "prompts.history"
    before = "".join(_line(f"p{n}") for n in range(2 * KEEP + 1))
    path.write_text(before)
    fd = os.open(path, os.O_RDWR)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX)
        problems = _saved(path, "blocked")
        assert _loaded(path) == []
        assert path.read_text() == before and len(problems) == 1
    finally:
        os.close(fd)


def test_browsing_keeps_the_draft_and_skips_blanks_repeats_and_keeps_long_ones_in_memory(tmp_path: Path) -> None:
    # Bug caught: the draft is lost on the second step, blanks or repeats are kept, or a huge prompt is written.
    path = tmp_path / "prompts.history"
    history = PromptHistory(path, str)
    assert history.older("draft") is None and not history.browsing
    for text in ("a", "a", "  \n", "x" * (MAX_BYTES + 1)):
        history.add(text)

    assert history.older("draft") == "x" * (MAX_BYTES + 1)
    assert history.older("ignored") == "a"
    assert history.older("ignored") is None and history.browsing
    assert history.newer() == "x" * (MAX_BYTES + 1)
    assert history.newer() == "draft" and not history.browsing
    assert history.newer() is None
    history.close()
    assert [json.loads(line)["text"] for line in path.read_text().splitlines()] == ["a"]
