"""The palette: ANSI by default, from a theme once one is chosen, with icons and marks kept."""

from __future__ import annotations

from collections.abc import Iterator

import pytest
from textual.theme import Theme

from cli.tui import styles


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
