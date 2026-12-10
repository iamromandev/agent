"""`tui` preferences read from the two settings files, and which theme they pick."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from cli.tui.prefs import Prefs, load_prefs, pick_theme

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


def test_the_project_theme_wins_over_the_global_one(folders: tuple[Path, Path]) -> None:
    # Bug caught: the global theme overrides the repository's (AC2).
    glob, ws = folders
    _put(glob, {"tui": {"theme": "nord"}})
    _put(ws / ".agent" / "settings.json", {"tui": {"theme": "dracula"}})

    prefs = load_prefs(ws)

    assert pick_theme(prefs, AVAILABLE, "textual-dark") == ("dracula", [])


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


@pytest.mark.parametrize(
    "tui, text",
    [("x", "tui must be an object"), ({"theme": 5}, "tui.theme"), ({"theme": "  "}, "tui.theme"), ({"keys": []}, "tui.keys")],
)
def test_a_wrong_type_is_a_warning_and_nothing_else_is_lost(folders: tuple[Path, Path], tui: object, text: str) -> None:
    # Bug caught: a wrong type raises, or one bad part drops the whole file.
    glob, ws = folders
    _put(glob, {"tui": tui})

    prefs = load_prefs(ws)

    assert prefs.global_theme is None
    assert len(prefs.warnings) == 1 and text in prefs.warnings[0]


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
