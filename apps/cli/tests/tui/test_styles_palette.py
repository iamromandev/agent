"""The palette: ANSI by default, from a theme once one is chosen, with icons and marks kept."""

from __future__ import annotations

from collections.abc import Iterator
from typing import cast

import pytest
from cli.tui import styles
from textual.theme import BUILTIN_THEMES, Theme


@pytest.fixture(autouse=True)
def _reset() -> Iterator[None]:
    yield
    styles.set_palette(styles.ANSI)


def test_the_palette_is_ansi_until_set_with_todays_colours() -> None:
    # Bug caught: today's look changes without a chosen theme (NFR4).
    p = styles.palette()
    assert p is styles.ANSI
    assert [s.color.name if s.color else None for s in (p.ok, p.error, p.modified, p.type_changed, p.accent)] == ["green", "red", "yellow", "magenta", "cyan"]
    assert p.notice["info"].dim and p.notice["warn"].color is not None and p.notice["warn"].color.name == "yellow"
    assert p.notice["error"].color is not None and p.notice["error"].color.name == "red" and p.notice["error"].bold
    assert (
        p.ok, p.error, p.modified, p.type_changed, p.accent, p.notice
    ) == (styles.OK, styles.ERROR, styles.MODIFIED, styles.TYPE_CHANGED, styles.ACCENT, styles.NOTICE)


def test_a_primary_only_theme_still_gets_a_colour_for_every_role() -> None:
    # Bug caught: roles the theme leaves out become uncoloured (derived colours ignored).
    p = styles.palette_of(Theme(name="x", primary="#112233"))
    roles = [p.ok, p.error, p.modified, p.type_changed, p.accent, p.notice["warn"], p.notice["error"]]
    assert all(s.color is not None for s in roles)


def test_palette_of_maps_theme_colours() -> None:
    # Bug caught: a role takes the wrong theme colour (AC12).
    theme = BUILTIN_THEMES["dracula"]
    p = styles.palette_of(theme)
    assert p.ok.color is not None and p.ok.color.name == str(theme.success).lower()
    assert p.error.color is not None and p.error.color.name == str(theme.error).lower()
    assert p.modified.color is not None and p.modified.color.name == str(theme.warning).lower()
    assert p.accent.color is not None and p.accent.color.name == (theme.accent or theme.primary).lower()
    assert p.notice["error"].bold and p.notice["info"].dim


def test_tool_title_and_notice_use_the_current_palette() -> None:
    # Bug caught: marks and notices keep the ANSI colours after a theme is set (AC12).
    p = styles.palette_of(BUILTIN_THEMES["dracula"])
    styles.set_palette(p)
    title = styles.tool_title("read a.py", "", "ok")
    assert title.spans[0].style == p.ok
    assert styles.notice_text("warn", "x").style == p.notice["warn"]


def test_icons_and_marks_stay_under_a_light_theme() -> None:
    # Bug caught: a themed palette drops the icon or mark, leaving meaning to colour alone (AC24, NFR5).
    styles.set_palette(styles.palette_of(BUILTIN_THEMES["textual-light"]))
    for level, icon in styles.ICONS.items():
        assert styles.notice_text(cast("styles.Level", level), "x").plain.startswith(icon)
    assert styles.tool_title("read", "", "ok").plain.startswith("✓")
    assert styles.tool_title("read", "", "error").plain.startswith("✗")
