"""Custom theme files: sources, precedence, symlinks, hostile colours and load time."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from textual.theme import BUILTIN_THEMES

from src.config.themes import load_themes

BUILTIN = set(BUILTIN_THEMES)


def _put(folder: Path, name: str, data: object) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    (folder / name).write_text(data if isinstance(data, str) else json.dumps(data), encoding="utf-8")


def _load(tmp_path: Path):
    return load_themes(tmp_path / "g", tmp_path / "w" / ".agent" / "themes", BUILTIN)


def test_a_symlinked_project_folder_or_file_loads_nothing_but_a_global_link_is_followed(tmp_path: Path) -> None:
    # Bug caught: a repository points .agent/themes or a file at another place and gets it read (AC11).
    real = tmp_path / "real"
    _put(real, "x.json", {"primary": "#111111"})
    ws = tmp_path / "w"
    (ws / ".agent").mkdir(parents=True)
    (ws / ".agent" / "themes").symlink_to(real)
    themes, warnings = _load(tmp_path)
    assert themes == [] and any("symlink" in w for w in warnings)
    (ws / ".agent" / "themes").unlink()
    (ws / ".agent" / "themes").mkdir()
    (ws / ".agent" / "themes" / "y.json").symlink_to(real / "x.json")
    themes, warnings = _load(tmp_path)
    assert themes == [] and any("y.json" in w for w in warnings)
    (tmp_path / "g").symlink_to(real)
    themes, _ = _load(tmp_path)
    assert [t.theme.name for t in themes] == ["x"]


def test_hostile_colours_are_refused_before_they_can_reach_css(tmp_path: Path) -> None:
    # Bug caught: a colour string such as `red; background: url(x)` is accepted and later interpolated (NFR2).
    for n, bad in enumerate(["red; background: url(x)", "red}\nbody{", "[red]x", ""]):
        _put(tmp_path / "g", f"h{n}.json", {"primary": "#112233", "accent": bad})
    themes, warnings = _load(tmp_path)
    assert themes == [] and len(warnings) == 4


@pytest.mark.parametrize("key", ["surface"])
def test_hostile_values_in_any_colour_key_are_refused(tmp_path: Path, key: str) -> None:
    # Bug caught: only accent is validated; another colour key reaches CSS unchecked.
    _put(tmp_path / "g", "h.json", {"primary": "#112233", key: "red; background: url(x)"})
    themes, warnings = _load(tmp_path)
    assert themes == [] and len(warnings) == 1 and "h.json" in warnings[0]


@pytest.mark.parametrize("value", ["rgba(1, 2, 3, 0.5)"])
def test_a_colour_that_is_not_opaque_is_refused(tmp_path: Path, value: str) -> None:
    # Bug caught: a transparent colour makes text or a background vanish.
    _put(tmp_path / "g", "t.json", {"primary": "#112233", "background": value})
    themes, warnings = _load(tmp_path)
    assert themes == [] and len(warnings) == 1


def test_a_symlinked_agent_folder_loads_nothing_with_one_warning(tmp_path: Path) -> None:
    # Bug caught: `.agent` itself is a link to elsewhere and its themes are read.
    real = tmp_path / "real"
    _put(real / "themes", "x.json", {"primary": "#111111"})
    ws = tmp_path / "w"
    ws.mkdir()
    (ws / ".agent").symlink_to(real)
    themes, warnings = _load(tmp_path)
    assert themes == [] and len(warnings) == 1 and "symlink" in warnings[0]
