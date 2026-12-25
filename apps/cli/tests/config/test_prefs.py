"""`tui` preferences read from the two settings files, and which theme they pick."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from src.config.prefs import Prefs, load_prefs, pick_theme

AVAILABLE = {"nord", "dracula", "textual-dark"}


@pytest.fixture
def folders(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> tuple[Path, Path]:
    config = tmp_path / "config"
    monkeypatch.setenv("XDG_CONFIG_HOME", str(config))
    ws = tmp_path / "ws"
    (ws / ".agent").mkdir(parents=True)
    (config / "agent").mkdir(parents=True)
    return config / "agent" / "settings.json", ws


def _put(path: Path, data: object) -> None:
    path.write_text(json.dumps(data))


def test_an_unknown_project_theme_warns_and_the_global_one_is_used(folders: tuple[Path, Path]) -> None:
    # Bug caught: a bad name stops the launch or silently drops the valid global one (AC3); the name is escaped.
    glob, ws = folders
    _put(glob, {"tui": {"theme": "nord"}})
    _put(ws / ".agent" / "settings.json", {"tui": {"theme": "no\x1b[31mpe"}})

    chosen, warnings = pick_theme(load_prefs(ws), AVAILABLE, "textual-dark")

    assert chosen == "nord"
    assert len(warnings) == 1 and "unknown theme" in warnings[0] and "using nord" in warnings[0]
    assert "\x1b" not in warnings[0]


def test_no_tui_key_picks_nothing(folders: tuple[Path, Path]) -> None:
    # Bug caught: the theme is set when the user asked for nothing (AC1: today's look).
    glob, ws = folders
    _put(glob, {"permissions": {"allow": []}})

    prefs = load_prefs(ws)

    assert prefs == Prefs(None, None, None, None, ())
    assert pick_theme(prefs, AVAILABLE, "textual-dark") == (None, [])


def test_a_project_symlink_is_refused_but_the_global_one_is_followed(folders: tuple[Path, Path], tmp_path: Path) -> None:
    # Bug caught: a repository points its settings file elsewhere, or a dotfiles-linked global file is ignored.
    glob, ws = folders
    real = tmp_path / "dotfiles.json"
    _put(real, {"tui": {"theme": "nord"}})
    glob.symlink_to(real)
    other = tmp_path / "other.json"
    _put(other, {"tui": {"theme": "dracula"}})
    (ws / ".agent" / "settings.json").symlink_to(other)

    prefs = load_prefs(ws)

    assert (prefs.global_theme, prefs.project_theme) == ("nord", None)


def test_notify_is_read_from_the_global_file_only(folders: tuple[Path, Path]) -> None:
    # Bug caught: `0` silently turns notifications off, or a repository decides whether the user is told (R18).
    glob, ws = folders
    project = ws / ".agent" / "settings.json"
    for value, expected, warnings in (
        (True, True, 0), (False, False, 0), ("bell", "bell", 0), (0, True, 1), (1, True, 1), ("off", True, 1),
    ):
        project.unlink(missing_ok=True)
        _put(glob, {"tui": {"notify": value}})
        prefs = load_prefs(ws)
        assert (type(prefs.notify), prefs.notify, len(prefs.warnings)) == (type(expected), expected, warnings), value

        _put(project, {"tui": {"notify": False}})
        again = load_prefs(ws)
        assert (again.notify, len(again.warnings)) == (expected, warnings + 1), value
