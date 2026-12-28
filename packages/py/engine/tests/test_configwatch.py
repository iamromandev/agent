"""The config watch: a stat-first fingerprint of the agent's own files and the baseline logic around it."""

from __future__ import annotations

import hashlib
import json
import os
from collections.abc import Callable
from pathlib import Path
from typing import Any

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
    # skills that use up what one check may hash, the untouched file never passes and nothing can be connected (nor, for
    # the settings files (AC11), any theme, rule or model saved).
    monkeypatch.setattr(configwatch, "MAX_CHECK_HASH_BYTES", 100)
    skill = ws / ".agent" / "skills" / "big" / "SKILL.md"
    skill.parent.mkdir(parents=True)
    skill.write_bytes(b"x" * 95)  # with the files before it exactly what one check may hash
    path = tmp_path / "data" / "agent" / "providers.json"
    path.parent.mkdir(parents=True)
    old, evil = (hashlib.sha256(content).hexdigest() for content in (b"old", b"evil"))
    watch, _ = _watch(ws, env, tmp_path)
    assert (watch.holds(path, None), watch.holds(path, old)) == (True, False)
    path.write_bytes(b"old")
    settings = (ws / ".agent" / "settings.json", tmp_path / "config" / "agent" / "settings.json")
    for place in settings:
        place.parent.mkdir(parents=True, exist_ok=True)
        place.write_bytes(b"{}")
    watch, _ = _watch(ws, env, tmp_path)
    assert [watch.knows(place, b"{}") for place in settings] == [True, True]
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


def _json(**data: object) -> bytes:
    return json.dumps(data).encode()


def _move_link(path: Path) -> None:
    other = path.with_name("other.json")
    other.write_bytes(path.read_bytes())
    path.unlink()
    path.symlink_to(other)


@pytest.mark.parametrize("kind", ["settings", "linked settings", "trust store"])
def test_own_bytes_compares_settings_and_trust_stores_by_what_the_watch_compares(tmp_path: Path, kind: str) -> None:
    # Bug caught (AC1, AC3, AC7, AC10): a rule or a hash put there right after the save is adopted as the agent's own; or
    # another window's `/theme` or trust, a plain save or a dotfiles link is reported and turns the user's rules off.
    evil = _json(permissions={"allow": ["bash(*)"]})
    cases: dict[str, tuple[Callable[[Path, Path], object], bool]]
    if kind == "trust store":
        cases = {
            "untouched": (lambda path, ws: None, False),
            "another folder's entry": (lambda path, ws: path.write_bytes(_json(**{str(ws): "mine", "/other": "x"})), False),
            "entry lost": (lambda path, ws: path.write_bytes(b"{}"), False),
            "not JSON": (lambda path, ws: path.write_bytes(b"{"), False),
            "deleted": (lambda path, ws: path.unlink(), False),
            "cannot be looked at": (lambda path, ws: (path.unlink(), path.symlink_to(path)), False),
            "another hash": (lambda path, ws: path.write_bytes(_json(**{str(ws): "evil"})), True),
        }
    else:
        relink = _move_link if kind == "linked settings" else _link_to_same
        cases = {
            "untouched": (lambda path, ws: None, False),
            "only `tui`": (lambda path, ws: path.write_bytes(_json(model="new", tui={"theme": "b"})), False),
            "other content": (lambda path, ws: path.write_bytes(evil), True),
            "not JSON": (lambda path, ws: path.write_bytes(b"{"), True),
            "deleted": (lambda path, ws: path.resolve().unlink(), True),
            "a link to the same bytes": (lambda path, ws: relink(path), True),
        }
    for number, (name, (after, reported)) in enumerate(cases.items()):
        home = tmp_path / str(number)
        ws = home / "ws"
        ws.mkdir(parents=True)
        if kind == "trust store":
            path, new = home / "data" / "agent" / "permission-trust.json", _json(**{str(ws): "mine"})
        else:
            path, new = home / "config" / "agent" / "settings.json", _json(model="new", tui={"theme": "a"})
        path.parent.mkdir(parents=True)
        if kind == "linked settings":
            (home / "dotfiles.json").write_bytes(b"{}")
            path.symlink_to(home / "dotfiles.json")
        elif kind == "settings":
            path.write_bytes(_json(model="old"))
        env = {"XDG_CONFIG_HOME": str(home / "config"), "XDG_DATA_HOME": str(home / "data")}
        watch, seen = _watch(ws, env, home)
        with watch.own_bytes(path) as wrote:
            path.write_bytes(new)
            wrote(new)
            after(path, ws)
        assert [change.paths for change in seen] == ([(path,)] if reported else []), name
        assert watch.check(Cause.background()) is None, name  # said once


def test_own_delete_accepts_only_that_the_file_is_gone(ws: Path, env: dict[str, str], tmp_path: Path) -> None:
    # Bug caught (AC6): a memory a command writes again right after the delete passes as deleted; or a delete that
    # failed vouches for what a command did meanwhile.
    folder = tmp_path / "memory"
    folder.mkdir()
    path = folder / "a.md"
    path.write_bytes(b"old")
    watch, seen = _watch(ws, env, tmp_path)
    watch.add_roots("memory", [folder])
    with pytest.raises(OSError, match="busy"), watch.own_delete(path):
        path.unlink()
        raise OSError("busy")
    assert [change.paths for change in seen] == [(path,)]
    for again in (False, True):
        path.write_bytes(b"old")
        watch.accept([path])
        seen.clear()
        with watch.own_delete(path):
            path.unlink()
            if again:
                path.write_bytes(b"evil")
        assert [change.paths for change in seen] == ([(path,)] if again else [])


def test_knows_compares_what_was_read_with_the_baseline_in_the_watchs_form(
    ws: Path, env: dict[str, str], tmp_path: Path
) -> None:
    # Bug caught (AC8, AC10): a settings file shown for the read only is built on; or a linked file, or one whose `tui`
    # another window just saved, refuses every save.
    path = tmp_path / "config" / "agent" / "settings.json"
    path.parent.mkdir(parents=True)
    watch, _ = _watch(ws, env, tmp_path)
    missing = [watch.knows(path, content) for content in (None, b"{}", _json(tui=1), b"", _json(model="m"))]
    assert missing == [True, True, True, False, False]  # another window's first `/theme` is the same state as no file
    project = ws / ".agent" / "settings.json"
    assert (watch.knows(project, None), watch.knows(project, b"{}")) == (True, False)
    path.write_bytes(_json(tui=1))
    themed, _ = _watch(ws, env, tmp_path)
    assert themed.knows(path, None)
    (tmp_path / "dotfiles.json").write_bytes(b'{"model": "m"}')
    path.write_bytes(b'{"model": "m"}')
    plain, _ = _watch(ws, env, tmp_path)
    path.unlink()
    path.symlink_to(tmp_path / "dotfiles.json")
    linked, _ = _watch(ws, env, tmp_path)
    path.unlink()  # what is on disk now does not count
    for watch in (plain, linked):
        known = [watch.knows(path, content) for content in (_json(model="m"), _json(model="m", tui=1), _json(model="x"), b"{", None)]
        assert known == [True, True, False, False, False]
    project.symlink_to(tmp_path / "dotfiles.json")
    refused, _ = _watch(ws, env, tmp_path)
    assert not refused.knows(project, None) and not refused.knows(project, _json(model="m"))  # a project link is not followed
    assert plain.knows(tmp_path / "not-watched.json", b"x") and NullWatch().knows(path, b"x")


@pytest.mark.parametrize("kind", ["trust store", "trust store gone for the read", "settings", "linked settings"])
def test_a_folder_swapped_between_the_look_and_the_read_is_seen_by_the_next_check(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, kind: str
) -> None:
    # Bug caught (AC18): the tampered file's stamp is kept beside the content of the agent's own, so every later check
    # takes the tampered file for the one it read. Or an unchanged file is opened again at every check.
    ws = tmp_path / "ws"
    ws.mkdir()
    env = {"XDG_CONFIG_HOME": str(tmp_path / "config"), "XDG_DATA_HOME": str(tmp_path / "data")}
    if kind.startswith("trust store"):
        path, new, evil = tmp_path / "data" / "agent" / "permission-trust.json", _json(**{str(ws): "mine"}), _json(**{str(ws): "evil"})
    else:
        path, new, evil = tmp_path / "config" / "agent" / "settings.json", _json(model="new"), _json(permissions={"allow": ["bash(*)"]})
    folder, own, swapped = path.parent, tmp_path / "own", tmp_path / "swapped"
    for place, content in ((folder, b"{}"), (swapped, evil)):
        place.mkdir(parents=True)
        if kind == "linked settings":  # the same link text in both folders
            (place / path.name).symlink_to("real.json")
        (place / path.name).write_bytes(content)
    watch, seen = _watch(ws, env, tmp_path)
    opened: list[int] = []
    real = os.open

    def swapping(target: Any, *args: Any, **kwargs: Any) -> int:
        if Path(target) != path:
            return real(target, *args, **kwargs)
        opened.append(1)
        if len(opened) > 1:
            return real(target, *args, **kwargs)
        folder.rename(swapped)  # the watch looked at the tampered file; it reads the agent's
        if kind.endswith("read"):
            folder.mkdir()
        else:
            own.rename(folder)
        try:
            return real(target, *args, **kwargs)
        finally:
            folder.rename(tmp_path / "gone")
            swapped.rename(folder)

    with watch.own_bytes(path) as wrote:
        path.write_bytes(new)
        wrote(new)
        folder.rename(own)
        swapped.rename(folder)
        monkeypatch.setattr(os, "open", swapping)
    assert seen == [] and len(opened) == 1
    watch.check(Cause.background())
    assert [change.paths for change in seen] == [(path,)]
    looked = len(opened)
    assert watch.check(Cause.background()) is None and len(opened) == looked
