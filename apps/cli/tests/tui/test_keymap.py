"""`build_keymap`: replace and add-only rules, refused project keys, kept interrupt and quit, clashes, bad entries."""

from __future__ import annotations

import pytest
from cli.tui.keymap import ACTIONS, DEFAULT, UNBOUND, _scope, build_keymap, normalise_key

DEFAULTS = {a.id: a.defaults for a in ACTIONS}


def keys(km, action: str) -> tuple[str, ...]:
    return km.keys_for(action)


def test_without_settings_every_action_has_its_default_and_nothing_is_applied() -> None:
    km = build_keymap(None, None)
    assert {a.id: km.keys_for(a.id) for a in ACTIONS} == DEFAULTS
    assert km.warnings == ()
    assert km.textual() == {}  # NFR4: no keymap is handed to Textual, so its bindings are untouched
    assert DEFAULT.keys == km.keys


def test_a_global_entry_replaces_the_defaults_and_names_its_source() -> None:
    km = build_keymap({"terminal.next_tab": ["Ctrl+Right", "ctrl+right"]}, None)
    assert km.keys["terminal.next_tab"] == (("ctrl+right", "global"),)  # case folded, a repeat kept once
    assert km.textual() == {"terminal.next_tab": "ctrl+right"}
    assert km.warnings == ()


def test_a_project_entry_adds_to_the_defaults_and_to_the_global_keys() -> None:
    km = build_keymap({"app.mode": ["f3"]}, {"app.terminal": ["f2"], "app.mode": ["f4"]})
    assert km.keys["app.terminal"] == (("ctrl+t", "default"), ("f2", "project"))
    assert km.keys["app.mode"] == (("f3", "global"), ("f4", "project"))
    assert km.textual() == {"app.terminal": "ctrl+t,f2", "app.mode": "f3,f4"}


@pytest.mark.parametrize(
    ("action", "key"),
    [
        ("app.quit", "enter"),  # AC14
        ("app.mode", "a"),
        ("app.terminal", "escape"),  # held by app.interrupt
        ("app.focus_chat", "ctrl+t"),  # held by app.terminal
        ("app.focus_chat", "shift+tab"),
        ("app.focus_chat", "space"),
        ("app.focus_chat", "Backspace"),
        ("app.focus_chat", "shift+left"),
        ("app.focus_chat", "end"),
        ("app.focus_chat", "delete"),
        ("app.focus_chat", "1"),
        ("app.focus_chat", "question_mark"),
        ("app.interrupt", "tab"),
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


def test_a_project_cannot_remove_a_key() -> None:
    km = build_keymap({"app.terminal": ["f2"]}, {"app.terminal": [], "app.interrupt": [], "app.quit": ["f9"]})
    assert keys(km, "app.terminal") == ("f2",)
    assert keys(km, "app.interrupt") == ("escape",)
    assert keys(km, "app.quit") == ("ctrl+c", "f9")


def test_a_global_entry_that_empties_interrupt_or_quit_is_refused_and_the_default_stays() -> None:
    km = build_keymap({"app.interrupt": [], "app.quit": []}, None)  # AC16
    assert keys(km, "app.interrupt") == ("escape",) and keys(km, "app.quit") == ("ctrl+c",)
    assert len(km.warnings) == 2 and "app.interrupt" in km.warnings[0]


def test_another_action_may_be_left_without_a_key() -> None:
    km = build_keymap({"input.paste_image": []}, None)
    assert keys(km, "input.paste_image") == ()
    assert km.textual() == {"input.paste_image": UNBOUND}  # Textual ignores an empty string, so a key nobody presses
    assert km.warnings == ()


def test_a_key_given_to_two_actions_in_one_scope_goes_to_the_earlier_one_with_a_warning() -> None:
    km = build_keymap({"app.terminal": ["tab"]}, None)
    assert keys(km, "app.mode") == ("tab",)
    assert keys(km, "app.terminal") == ()
    assert len(km.warnings) == 1 and "tab" in km.warnings[0] and "app.mode" in km.warnings[0]


def test_interrupt_and_quit_keep_their_keys_even_against_an_earlier_action() -> None:
    km = build_keymap({"app.mode": ["escape", "ctrl+c"]}, None)
    assert keys(km, "app.interrupt") == ("escape",) and keys(km, "app.quit") == ("ctrl+c",)
    assert keys(km, "app.mode") == ()
    assert len(km.warnings) == 2


def test_the_same_key_on_actions_of_different_scopes_is_not_a_clash() -> None:
    km = build_keymap({"dialog.close": ["escape", "f6"], "viewer.page_up": ["f6"]}, None)  # one scope: a clash
    assert keys(km, "viewer.page_up") == ()
    assert len(km.warnings) == 1
    assert build_keymap(None, None).warnings == ()  # escape is interrupt's and dialog.close's by default


def test_dialog_close_keeps_q_only_on_the_screens_that_bind_it_today() -> None:
    km = build_keymap(None, {"dialog.close": ["ctrl+g"]})
    assert km.textual() == {"dialog.close": "escape,ctrl+g", "dialog.close.q": "escape,q,ctrl+g"}
    km = build_keymap({"dialog.close": ["ctrl+q"]}, None)  # AC18
    assert km.textual() == {"dialog.close": "ctrl+q", "dialog.close.q": "ctrl+q"}


def test_bad_entries_are_each_one_warning_and_the_rest_still_load() -> None:  # AC20
    km = build_keymap(
        {"app.nope": ["f1"], "app.mode": "tab", "app.terminal": ["ctrl+??"], "app.focus_chat": ["f7", 3, "ctrl+ctrl+x", "nonsense"]},
        None,
    )
    assert keys(km, "app.focus_chat") == ("f7",)
    assert keys(km, "app.mode") == ("tab",) and keys(km, "app.terminal") == ("ctrl+t",)
    assert len(km.warnings) == 3 + 3  # the three entries, and three bad keys inside the fourth
    assert all(w.startswith("settings.json: tui.keys") for w in km.warnings)


def test_a_non_object_is_ignored_and_warnings_are_escaped() -> None:
    assert build_keymap("tab", ["x"]).warnings == ()  # `Prefs` already warned about the shape
    km = build_keymap({"[red]bad\x1b[0m": ["f1"]}, {"app.mode": ["[bold]\x1b"]})
    assert len(km.warnings) == 2
    assert all("\x1b" not in w for w in km.warnings)
    assert "[red]bad" in km.warnings[0]


@pytest.mark.parametrize("name", ["f2", "F24", "ctrl+shift+pageup", "shift+enter", "ctrl+backslash", "alt+x", "ctrl+?", "x", "tab", "plus", "+", "ctrl++", "Ctrl+Plus"])
def test_valid_key_names(name: str) -> None:
    assert normalise_key(name) is not None


@pytest.mark.parametrize("name", ["", "ctrl+", "ctrl+ctrl+t", "foo+t", "f25", "nonsense", "ctrl+??", " "])
def test_invalid_key_names(name: str) -> None:
    assert normalise_key(name) is None


def test_normalise_plus() -> None:
    # Bug caught: `+` cannot be bound because the separator eats it; Textual calls the key `plus`.
    assert normalise_key("+") == "plus" and normalise_key("plus") == "plus"
    assert normalise_key("ctrl++") == "ctrl+plus" and normalise_key("Ctrl+Plus") == "ctrl+plus"
    assert normalise_key("ctrl+++") is None and normalise_key("ctrl+") is None
    assert build_keymap({"app.terminal": ["ctrl++"]}, None).keys_for("app.terminal") == ("ctrl+plus",)


def _no_shared_key(km) -> None:
    seen: dict[tuple[str, str], str] = {}
    for action in ACTIONS:
        for key in km.keys_for(action.id):
            assert (_scope(action.id), key) not in seen, (key, action.id, seen[(_scope(action.id), key)])
            seen[(_scope(action.id), key)] = action.id


def test_interrupt_on_ctrl_c_leaves_quit_its_own_key_and_the_warnings_agree() -> None:
    # Bug caught: the fallback gave quit its default ctrl+c again, so both actions shared it.
    km = build_keymap({"app.interrupt": ["ctrl+c"]}, None)
    _no_shared_key(km)
    assert keys(km, "app.quit") == ("ctrl+c",) and keys(km, "app.interrupt") == ("escape",)
    assert not any("kept for" in w for w in km.warnings)  # no clash warning that the outcome contradicts
    assert len(km.warnings) == 2 and "took 'ctrl+c' back" in km.warnings[0]


def test_quit_on_escape_falls_back_to_its_free_default() -> None:
    km = build_keymap({"app.quit": ["escape"]}, None)
    assert keys(km, "app.interrupt") == ("escape",) and keys(km, "app.quit") == ("ctrl+c",)
    _no_shared_key(km)


@pytest.mark.parametrize("glob", [{"app.interrupt": ["ctrl+c"], "app.quit": ["escape"]}, {"app.quit": ["escape", "ctrl+c"], "app.interrupt": ["ctrl+c"]}, {"app.mode": ["escape", "ctrl+c"], "app.quit": ["escape"]}])
def test_no_scope_ever_has_a_duplicate_key(glob: dict[str, list[str]]) -> None:
    km = build_keymap(glob, {"app.terminal": ["escape", "ctrl+c"]})
    _no_shared_key(km)
    assert keys(km, "app.interrupt") and keys(km, "app.quit")


def test_warnings_are_capped_per_file_and_keys_per_action() -> None:
    # Bug caught: a huge settings file floods the transcript.
    unknown = {f"x{i}": ["f1"] for i in range(100)}
    km = build_keymap(unknown, unknown)
    glob = [w for w in km.warnings if w.startswith("settings.json")]
    proj = [w for w in km.warnings if w.startswith(".agent/settings.json")]
    assert len(glob) == 21 and glob[-1] == "settings.json: and 80 more warnings"
    assert len(proj) == 21 and proj[-1] == ".agent/settings.json: and 80 more warnings"
    many = build_keymap({"app.terminal": [f"f{i}" for i in range(1, 25)]}, None)
    assert len(keys(many, "app.terminal")) == 20
    assert sum("20 keys" in w for w in many.warnings) == 1


def test_a_project_cannot_take_a_key_the_chat_input_edits_with_but_the_global_file_can() -> None:
    # Bug caught: a repository binds ctrl+k / ctrl+a / f6 and breaks text editing in the input.
    for key in ("ctrl+k", "ctrl+a", "ctrl+e", "ctrl+shift+k", "f6", "ctrl+z", "alt+backspace"):
        km = build_keymap(None, {"app.terminal": [key]})
        assert keys(km, "app.terminal") == ("ctrl+t",), key
        assert len(km.warnings) == 1 and "refused" in km.warnings[0], key
    assert keys(build_keymap({"app.terminal": ["ctrl+k"]}, None), "app.terminal") == ("ctrl+k",)
