"""Custom theme files: sources, precedence, symlinks, hostile colours and load time."""

from __future__ import annotations

import json
import os
import time
from pathlib import Path

import pytest
from cli.tui import themes as themes_module
from cli.tui.themes import MAX_WARNINGS, load_themes
from textual.theme import BUILTIN_THEMES

BUILTIN = set(BUILTIN_THEMES)


def _put(folder: Path, name: str, data: object) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    (folder / name).write_text(data if isinstance(data, str) else json.dumps(data), encoding="utf-8")


def _load(tmp_path: Path):
    return load_themes(tmp_path / "g", tmp_path / "w" / ".agent" / "themes", BUILTIN)


def test_a_valid_file_loads_with_its_source_and_a_bad_colour_warns_by_file_name(tmp_path: Path) -> None:
    # Bug caught: a bad file hides the good ones, or its warning does not say which file (AC9).
    _put(tmp_path / "g", "midnight.json", {"primary": "#112233", "dark": False, "success": "#00ff00"})
    _put(tmp_path / "g", "bad.json", {"primary": "notacolour"})
    themes, warnings = _load(tmp_path)
    assert [(t.theme.name, t.source, t.theme.dark, t.theme.success) for t in themes] == [("midnight", "global", False, "#00ff00")]
    assert len(warnings) == 1 and "bad.json" in warnings[0]


def test_project_replaces_global_and_a_builtin_name_is_skipped(tmp_path: Path) -> None:
    # Bug caught: a global theme beats the project's, or a file overrides a built-in (AC10).
    _put(tmp_path / "g", "acme.json", {"primary": "#111111"})
    _put(tmp_path / "w" / ".agent" / "themes", "acme.json", {"primary": "#222222"})
    _put(tmp_path / "g", "nord.json", {"primary": "#333333"})
    themes, warnings = _load(tmp_path)
    assert [(t.theme.name, t.source, t.theme.primary) for t in themes] == [("acme", "project", "#222222")]
    assert any("nord.json" in w and "built-in" in w for w in warnings)


def test_a_case_insensitive_duplicate_keeps_the_first(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # Bug caught: two names differing in case both load and one shadows the other (runs on case-insensitive file systems too).
    _put(tmp_path / "g", "Ab.json", {"primary": "#111111"})
    monkeypatch.setattr(themes_module, "_entries", lambda directory, source, warnings: (["Ab.json", "aB.json"], None) if source == "global" else ([], None))
    themes, warnings = _load(tmp_path)
    assert [t.theme.name for t in themes] == ["Ab"] and len(warnings) == 1 and "aB.json" in warnings[0]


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


def test_non_bool_dark_unknown_keys_and_odd_names(tmp_path: Path) -> None:
    # Bug caught: a string `dark` is truthy; an unknown key or bad stem is silently accepted.
    _put(tmp_path / "g", "d.json", {"primary": "#111111", "dark": "no"})
    _put(tmp_path / "g", "u.json", {"primary": "#111111", "weird": 1})
    _put(tmp_path / "g", "bad name.json", {"primary": "#111111"})
    themes, warnings = _load(tmp_path)
    assert [t.theme.name for t in themes] == ["u"]
    assert len(warnings) == 3


def test_warnings_are_capped(tmp_path: Path) -> None:
    # Bug caught: a folder of 100 bad files floods the launch warnings.
    for n in range(30):
        _put(tmp_path / "g", f"b{n:02}.json", "{")
    _, warnings = _load(tmp_path)
    assert len(warnings) == MAX_WARNINGS + 1 and warnings[-1] == f"and {30 - MAX_WARNINGS} more theme warnings"


def test_fifty_files_load_fast(tmp_path: Path) -> None:
    # Bug caught: loading is quadratic or re-reads files (AC23).
    for n in range(50):
        _put(tmp_path / "g", f"t{n}.json", {"primary": "#112233", "accent": "#445566", "dark": n % 2 == 0})
    _load(tmp_path)
    start = time.perf_counter()
    themes, _ = _load(tmp_path)
    assert len(themes) == 50 and time.perf_counter() - start < 0.02


def test_unreadable_files_warn_once_each_and_the_others_still_load(tmp_path: Path) -> None:
    # Bug caught: an oversized, non-UTF-8, FIFO or directory entry hangs the launch or hides the good theme.
    g = tmp_path / "g"
    _put(g, "good.json", {"primary": "#111111"})
    _put(g, "big.json", '{"primary": "#111111", "pad": "' + "x" * (70 * 1024) + '"}')
    (g / "bin.json").write_bytes(b"\xff\xfe\x00{")
    os.mkfifo(g / "pipe.json")
    (g / "dir.json").mkdir()
    themes, warnings = _load(tmp_path)
    assert [t.theme.name for t in themes] == ["good"]
    for name in ("big", "bin", "pipe", "dir"):
        assert sum(f"{name}.json" in w for w in warnings) == 1
    assert len(warnings) == 4


@pytest.mark.parametrize("key", ["primary", "error", "background", "surface"])
def test_hostile_values_in_any_colour_key_are_refused(tmp_path: Path, key: str) -> None:
    # Bug caught: only accent is validated; another colour key reaches CSS unchecked.
    _put(tmp_path / "g", "h.json", {"primary": "#112233", key: "red; background: url(x)"})
    themes, warnings = _load(tmp_path)
    assert themes == [] and len(warnings) == 1 and "h.json" in warnings[0]


@pytest.mark.parametrize("value", ["transparent", "rgba(1, 2, 3, 0.5)"])
def test_a_colour_that_is_not_opaque_is_refused(tmp_path: Path, value: str) -> None:
    # Bug caught: a transparent colour makes text or a background vanish.
    _put(tmp_path / "g", "t.json", {"primary": "#112233", "background": value})
    themes, warnings = _load(tmp_path)
    assert themes == [] and len(warnings) == 1


def test_project_file_without_primary_warns_and_unknown_keys_do_not_stop_a_good_file(tmp_path: Path) -> None:
    # Bug caught: a missing primary loads a half theme, or an unknown key rejects the whole file.
    folder = tmp_path / "w" / ".agent" / "themes"
    _put(folder, "nop.json", {"accent": "#112233"})
    _put(folder, "extra.json", {"primary": "#112233", "nonsense": 1})
    themes, warnings = _load(tmp_path)
    assert [t.theme.name for t in themes] == ["extra"]
    assert any("nop.json" in w and "primary" in w for w in warnings) and any("extra.json" in w and "unknown" in w for w in warnings)


def test_a_symlinked_agent_folder_loads_nothing_with_one_warning(tmp_path: Path) -> None:
    # Bug caught: `.agent` itself is a link to elsewhere and its themes are read.
    real = tmp_path / "real"
    _put(real / "themes", "x.json", {"primary": "#111111"})
    ws = tmp_path / "w"
    ws.mkdir()
    (ws / ".agent").symlink_to(real)
    themes, warnings = _load(tmp_path)
    assert themes == [] and len(warnings) == 1 and "symlink" in warnings[0]


def test_a_missing_project_folder_is_silent(tmp_path: Path) -> None:
    # Bug caught: a workspace with no `.agent` warns on every launch.
    (tmp_path / "w").mkdir()
    assert _load(tmp_path) == ([], [])
