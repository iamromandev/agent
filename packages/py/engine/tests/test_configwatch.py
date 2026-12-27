"""The config watch: a stat-first fingerprint of the agent's own files and the baseline logic around it."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Callable
from pathlib import Path

import pytest

from engine import configwatch
from engine.configwatch import (
    Cause,
    Change,
    ConfigWatch,
    NullWatch,
    WatchedSet,
)


@pytest.fixture
def env(tmp_path: Path) -> dict[str, str]:
    return {"XDG_CONFIG_HOME": str(tmp_path / "config"), "XDG_DATA_HOME": str(tmp_path / "data")}


@pytest.fixture
def ws(tmp_path: Path) -> Path:
    root = tmp_path / "ws"
    (root / ".agent").mkdir(parents=True)
    return root


def _watch(ws: Path, env: dict[str, str], tmp_path: Path) -> tuple[ConfigWatch, list[Change]]:
    seen: list[Change] = []
    watched = WatchedSet.for_run(ws, env, tmp_path / "home")
    return ConfigWatch(watched, seen.append), seen


def test_a_trust_store_or_marker_change_has_its_own_area_and_a_folder_that_overlaps_the_config_is_refused(
    ws: Path, env: dict[str, str], tmp_path: Path
) -> None:
    # Bug caught: the memory folder inside (or around) the agent's config being watched under its own area,
    # which would hide project/global changes from the trust reaction.
    data = tmp_path / "data" / "agent"
    data.mkdir(parents=True)
    watch, seen = _watch(ws, env, tmp_path)

    (data / "permission-trust.json").write_text(json.dumps({str(ws): "abc"}))
    (data / "config-changed.json").write_text("{}")
    watch.check(Cause.background())

    assert seen[0].areas == frozenset({"trust", "marker"})

    # --- the memory folder
    watch, _ = _watch(ws, env, tmp_path)
    inside = ws / ".agent" / "skills" / "mine"
    around = ws / ".agent"

    warnings = watch.add_roots("p", [inside, around])

    assert len(warnings) == 2 and all(w.startswith("p: watched folder ") and w.endswith("overlaps the agent's config; not watched") for w in warnings)
    assert watch.watched.owners == {}
    mine = tmp_path / "memory"
    mine.mkdir()
    assert watch.add_roots("memory", [mine, inside], "memory")[0].startswith("memory: watched folder ")
    assert watch.watched.owners == {mine: "memory"} and watch.watched.area_of(mine / "a.md") == "memory"


def _link_to_same(path: Path) -> None:
    other = path.with_name("elsewhere.json")
    path.rename(other)
    path.symlink_to(other)


@pytest.mark.parametrize(
    ("after", "reported"),
    [
        (lambda path: None, False),
        (lambda path: path.write_bytes(b"tampered"), True),
        (lambda path: path.unlink(), True),
        (_link_to_same, True),
    ],
    ids=["untouched", "other bytes", "deleted", "a link to the same bytes"],
)
def test_own_bytes_accepts_only_the_bytes_the_agent_wrote(
    ws: Path, env: dict[str, str], tmp_path: Path, after: Callable[[Path], object], reported: bool
) -> None:
    # Bug caught (R23): whatever a command put there right after the write is adopted as the agent's own.
    path = tmp_path / "data" / "agent" / "providers.json"
    path.parent.mkdir(parents=True)
    path.write_bytes(b"old")
    watch, seen = _watch(ws, env, tmp_path)
    with watch.own_bytes(path) as wrote:
        path.write_bytes(b"new")
        wrote(b"new")
        after(path)
    assert [change.paths for change in seen] == ([(path,)] if reported else [])
    assert watch.check(Cause.background()) is None  # said once


def test_own_bytes_accepts_nothing_when_nothing_was_written_or_the_write_failed(
    ws: Path, env: dict[str, str], tmp_path: Path
) -> None:
    # Bug caught (R23): a read that refuses, or a removal that finds nothing, vouches for a file a command changed; or
    # the agent's own write hides a change that came before it.
    path = tmp_path / "data" / "agent" / "providers.json"
    path.parent.mkdir(parents=True)
    watch, seen = _watch(ws, env, tmp_path)
    with watch.own_bytes(path):
        path.write_bytes(b"one")
    assert len(seen) == 1
    with pytest.raises(OSError, match="full"), watch.own_bytes(path) as wrote:
        path.write_bytes(b"two")
        wrote(b"two")
        raise OSError("full")
    assert len(seen) == 2
    path.write_bytes(b"three")
    with watch.own_bytes(path) as wrote:
        assert len(seen) == 3
        path.write_bytes(b"four")
        wrote(b"four")
    assert len(seen) == 3


def test_holds_says_whether_bytes_that_were_read_are_the_baselines(
    ws: Path, env: dict[str, str], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Bug caught (R23): a file a command showed for the read only passes for the one the watch accepted; or, beside large
    # skills that use up what one check may hash, the untouched file never passes and nothing can be connected.
    monkeypatch.setattr(configwatch, "MAX_CHECK_HASH_BYTES", 100)
    skill = ws / ".agent" / "skills" / "big" / "SKILL.md"
    skill.parent.mkdir(parents=True)
    skill.write_bytes(b"x" * 99)
    path = tmp_path / "data" / "agent" / "providers.json"
    path.parent.mkdir(parents=True)
    old, evil = (hashlib.sha256(content).hexdigest() for content in (b"old", b"evil"))
    watch, _ = _watch(ws, env, tmp_path)
    assert (watch.holds(path, None), watch.holds(path, old)) == (True, False)
    path.write_bytes(b"old")
    watch, _ = _watch(ws, env, tmp_path)
    path.write_bytes(b"evil")  # what is on disk now does not count
    assert [watch.holds(path, digest) for digest in (old, evil, None)] == [True, False, False]
    path.unlink()
    path.symlink_to(tmp_path / "elsewhere.json")
    linked, _ = _watch(ws, env, tmp_path)
    assert not linked.holds(path, None)  # a link is not "no file"
    assert watch.holds(tmp_path / "not-watched.json", evil) and NullWatch().holds(path, evil)


def test_own_bytes_adopts_the_folders_the_write_created(ws: Path, env: dict[str, str], tmp_path: Path) -> None:
    # Bug caught: the first save into a new folder is reported as a command's change.
    folder = tmp_path / "config" / "agent" / "commands"
    watch, seen = _watch(ws, env, tmp_path)
    with watch.own_bytes(folder / "sub" / "x.md") as wrote:
        (folder / "sub").mkdir(parents=True)
        (folder / "sub" / "x.md").write_bytes(b"new")
        wrote(b"new")
    assert seen == []
