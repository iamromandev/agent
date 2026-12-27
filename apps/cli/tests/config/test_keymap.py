"""`build_keymap`: replace and add-only rules, refused project keys, kept interrupt and quit, clashes, bad entries."""

from __future__ import annotations

import pytest

from src.config.keymap import ACTIONS, _scope, build_keymap, describe

DEFAULTS = {a.id: a.defaults for a in ACTIONS}


def keys(km, action: str) -> tuple[str, ...]:
    return km.keys_for(action)


@pytest.mark.parametrize(
    ("action", "key"),
    [
        ("app.quit", "enter"),  # AC14
        ("app.terminal", "escape"),  # held by app.interrupt
        ("app.focus_chat", "ctrl+q"),  # Textual's own quit key
    ],
)
def test_a_project_key_that_types_text_or_is_held_is_refused_with_one_warning(action: str, key: str) -> None:
    km = build_keymap(None, {action: [key]})
    assert {a.id: km.keys_for(a.id) for a in ACTIONS} == DEFAULTS
    assert km.textual() == {}
    assert len(km.warnings) == 1
    assert ".agent/settings.json" in km.warnings[0] and action in km.warnings[0] and "refused" in km.warnings[0]


def test_a_project_key_held_by_a_global_key_or_an_earlier_project_key_is_refused() -> None:
    km = build_keymap({"app.terminal": ["f2"]}, {"app.focus_chat": ["f2", "f5"], "terminal.prev_tab": ["f5"]})
    assert keys(km, "app.focus_chat") == ("ctrl+backslash", "f5")
    assert keys(km, "terminal.prev_tab") == ("ctrl+pageup",)
    assert len(km.warnings) == 2


def test_a_global_entry_that_empties_interrupt_or_quit_is_refused_and_the_default_stays() -> None:
    km = build_keymap({"app.interrupt": [], "app.quit": []}, None)  # AC16
    assert keys(km, "app.interrupt") == ("escape",) and keys(km, "app.quit") == ("ctrl+c",)
    assert len(km.warnings) == 2 and "app.interrupt" in km.warnings[0]


def test_a_non_object_is_ignored_and_warnings_are_escaped() -> None:
    assert build_keymap("tab", ["x"]).warnings == ()  # `Prefs` already warned about the shape
    km = build_keymap({"[red]bad\x1b[0m": ["f1"]}, {"app.mode": ["[bold]\x1b"]})
    assert len(km.warnings) == 2
    assert all("\x1b" not in w for w in km.warnings)
    assert "[red]bad" in km.warnings[0]


def _no_shared_key(km) -> None:
    seen: dict[tuple[str, str], str] = {}
    for action in ACTIONS:
        for key in km.keys_for(action.id):
            assert (_scope(action.id), key) not in seen, (key, action.id, seen[(_scope(action.id), key)])
            seen[(_scope(action.id), key)] = action.id


def test_a_key_the_user_gave_to_another_viewer_action_stays_with_it() -> None:
    # Bug caught: the new default `d` of the diff viewer's source taking over a key from the user's settings.
    km = build_keymap({"viewer.page_down": ["d"]}, None)
    assert keys(km, "viewer.page_down") == ("d",) and keys(km, "viewer.source") == ()
    assert build_keymap(None, None).keys_for("viewer.source") == ("d",)
    _no_shared_key(km)


LAYOUT_KEYS = {
    "viewer.files": "b",
    "viewer.view": "v",
    "viewer.next_change": "right_square_bracket",
    "viewer.prev_change": "left_square_bracket",
    "viewer.line_down": "j",
    "viewer.line_up": "k",
    "viewer.top": "home",
    "viewer.bottom": "end",
}


def test_the_viewers_layout_keys_are_listed_and_give_way_to_a_key_the_user_gave_away() -> None:
    # Bug caught: a new action missing from `/keys`, or its default taking a key the user's settings already use.
    listed = describe(build_keymap(None, None)).splitlines()
    assert all(f"{action}  {key} (default)" in listed for action, key in LAYOUT_KEYS.items())
    km = build_keymap({"viewer.source": ["j"]}, None)
    assert keys(km, "viewer.source") == ("j",) and keys(km, "viewer.line_down") == ()
    _no_shared_key(km)


def test_quit_on_escape_falls_back_to_its_free_default() -> None:
    km = build_keymap({"app.quit": ["escape"]}, None)
    assert keys(km, "app.interrupt") == ("escape",) and keys(km, "app.quit") == ("ctrl+c",)
    _no_shared_key(km)
