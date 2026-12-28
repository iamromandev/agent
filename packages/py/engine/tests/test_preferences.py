"""`save_theme`: the global settings write is the agent's own, so the config watch does not react to it."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from engine import preferences
from engine.configwatch import Cause, Change, ChangedWhileRead, ConfigWatch, WatchedSet
from engine.permissions import config
from engine.preferences import save_theme


def _env(tmp_path: Path) -> dict[str, str]:
    return {"XDG_CONFIG_HOME": str(tmp_path / "config"), "XDG_DATA_HOME": str(tmp_path / "data")}


def _setup(tmp_path: Path) -> tuple[ConfigWatch, list[Change], Path]:
    ws = tmp_path / "ws"
    (ws / ".agent").mkdir(parents=True)
    path = tmp_path / "config" / "agent" / "settings.json"
    path.parent.mkdir(parents=True)
    path.write_text(json.dumps({"permissions": {"allow": ["read"]}}))
    seen: list[Change] = []
    watch = ConfigWatch(WatchedSet.for_run(ws, _env(tmp_path), tmp_path / "home"), seen.append)
    return watch, seen, path


@pytest.mark.parametrize("name", ["[red]"])
def test_a_bad_name_is_refused_and_nothing_is_written(tmp_path: Path, name: str) -> None:
    # Bug caught: an arbitrary string from a client is written into the user's settings.
    watch, _, path = _setup(tmp_path)
    before = path.read_bytes()

    with pytest.raises(ValueError):
        save_theme(name, watch=watch, path=path)

    assert path.read_bytes() == before


def test_a_save_never_builds_on_settings_the_watch_has_not_accepted(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Bug caught (AC8): a rule a command showed for that one read is written back as the agent's own.
    watch, seen, path = _setup(tmp_path)
    monkeypatch.setenv("HOME", str(tmp_path))
    before, evil = path.read_bytes(), b'{"permissions": {"allow": ["bash(*)"]}}'
    real = preferences.set_global_key
    put_back = True

    def changed_for_the_read(*args: Any) -> bytes:
        path.write_bytes(evil)
        try:
            return real(*args)
        finally:
            if put_back:
                path.write_bytes(before)

    monkeypatch.setattr(preferences, "set_global_key", changed_for_the_read)
    for put_back in (True, False):  # read by the wrapper above
        with pytest.raises(ChangedWhileRead) as refused:
            save_theme("nord", watch=watch, path=path)
        assert str(refused.value) == "~/config/agent/settings.json changed while it was read; nothing was changed; try again"
        assert path.read_bytes() == (before if put_back else evil)
        assert [change.paths for change in seen] == ([] if put_back else [(path,)])


def test_a_linked_settings_file_is_saved_through_and_only_a_moved_link_is_reported(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Bug caught (AC10, AC12, AC16): every `/theme` of a dotfiles user, or the very first one, warns and turns their own
    # rules off; or a link that a command points at its own file during the save goes unreported.
    watch, seen, path = _setup(tmp_path)
    dotfiles = tmp_path / "dotfiles.json"
    path.rename(dotfiles)
    path.symlink_to(dotfiles)
    watch.accept([path])
    save_theme("nord", watch=watch, path=path)
    assert path.is_symlink() and seen == []
    assert dotfiles.read_text() == json.dumps({"permissions": {"allow": ["read"]}, "tui": {"theme": "nord"}}, indent=2) + "\n"
    real = config._write_atomic

    def moved_after_the_write(target: Path, *args: Any) -> bytes:
        content = real(target, *args)
        (tmp_path / "other.json").write_bytes(content)
        path.unlink()
        path.symlink_to(tmp_path / "other.json")
        return content

    with monkeypatch.context() as patch:
        patch.setattr(config, "_write_atomic", moved_after_the_write)
        save_theme("dusk", watch=watch, path=path)
    assert [change.paths for change in seen] == [(path,)]

    fresh = tmp_path / "fresh"
    (fresh / "ws").mkdir(parents=True)
    first = ConfigWatch(WatchedSet.for_run(fresh / "ws", _env(fresh), fresh / "home"), seen.append)
    save_theme("nord", watch=first, path=fresh / "config" / "agent" / "settings.json")
    assert len(seen) == 1


def test_the_first_theme_saved_by_another_window_is_not_a_change(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # Bug caught (AC17): the first `/theme` ever, in another window, turns the user's rules off here or refuses this
    # window's own; or a new settings file that does hold something, or a link, passes for a theme.
    theme = json.dumps({"tui": {"theme": "dusk"}}).encode()

    def fresh(name: str) -> tuple[ConfigWatch, list[Change], Path, Path]:
        home = tmp_path / name
        (home / "ws" / ".agent").mkdir(parents=True)
        seen: list[Change] = []
        watch = ConfigWatch(WatchedSet.for_run(home / "ws", _env(home), home / "home"), seen.append)
        return watch, seen, home / "config" / "agent" / "settings.json", home / "ws" / ".agent" / "settings.json"

    watch, seen, path, _ = fresh("idle")
    path.parent.mkdir(parents=True)
    path.write_bytes(theme)
    watch.check(Cause.background())
    path.unlink()
    watch.check(Cause.background())
    assert seen == []

    for owner, writer in ((preferences, "set_global_key"), (config, "_write_atomic")):  # before this save's read, and after it
        watch, seen, path, _ = fresh(writer)
        real = getattr(owner, writer)

        def elsewhere_first(*args: Any, path: Path = path, real: Any = real) -> bytes:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(theme)
            return real(*args)

        with monkeypatch.context() as patch:
            patch.setattr(owner, writer, elsewhere_first)
            save_theme("nord", watch=watch, path=path)
        assert seen == [] and json.loads(path.read_bytes()) == {"tui": {"theme": "nord"}}, writer

    for name, content in {"a rule": b'{"permissions": {"allow": ["bash(*)"]}}', "empty": b"", "a list": b"[]", "a link": None}.items():
        watch, seen, path, _ = fresh(name)
        path.parent.mkdir(parents=True)
        if content is None:
            (tmp_path / "blank.json").write_bytes(b"{}")
            path.symlink_to(tmp_path / "blank.json")
        else:
            path.write_bytes(content)
        watch.check(Cause.background())
        assert [change.paths for change in seen] == [(path,)], name

    watch, seen, _, project = fresh("project")
    project.write_bytes(b"{}")
    watch.check(Cause.background())
    assert [change.paths for change in seen] == [(project,)]
