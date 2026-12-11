from __future__ import annotations

from engine.session.records import (
    clean_title,
)

# --- chosen titles (R2) and fork titles (R6) ----------------------------------------------------


def test_clean_title_collapses_whitespace_and_trims_the_ends() -> None:
    assert clean_title("  fix   the\nbug  ") == "fix the bug"


