"""The app's keys: the action table and the keymap built from the two settings files. Pure: no Textual app, no IO.

`tui.keys` maps an action id to a list of key names. The global file replaces an action's keys; the project file only
adds keys, and a repository can never take another action's key, a key the user types text with, or the keys of
`app.interrupt` and `app.quit`."""

from __future__ import annotations

import string
from collections.abc import Mapping
from dataclasses import dataclass

from sdk.text import escape_display
from textual.keys import Keys, _character_to_key
from textual.widgets import TextArea

GLOBAL_FILE = "settings.json"
PROJECT_FILE = ".agent/settings.json"
UNBOUND = "unbound"  # Textual ignores an empty key string, so an action with no key is given one nobody can press
MODIFIERS = ("ctrl", "shift", "alt", "meta", "super", "hyper")  # the canonical order
PROTECTED = ("app.interrupt", "app.quit")  # each always keeps a key
TEXTUAL_QUIT = "ctrl+q"  # Textual's own quit key: it stays the app's unless the global file uses it for something else
SHOWN = 40  # characters of a name from a file that a warning shows
MAX_WARNINGS = 20  # per settings file, then one `and N more warnings` line
MAX_KEYS = 20  # per action; the rest of a longer list is ignored


def _printable_names() -> frozenset[str]:
    return frozenset(_character_to_key(chr(c)) for c in range(32, 127))


_PRINTABLE = _printable_names() | frozenset(string.ascii_lowercase + string.digits)
_NAMED = frozenset({"enter", "space", "backspace", "delete", "up", "down", "left", "right", "home", "end", "tab"})
_BASES = (
    frozenset(v.value.rsplit("+", 1)[-1] for v in Keys if len(v.value.rsplit("+", 1)[-1]) > 1)
    | _PRINTABLE
    | frozenset(f"f{n}" for n in range(1, 25))
)


def _editing_keys() -> frozenset[str]:
    """The keys the chat input (a `TextArea`) edits with, each also with shift added or removed."""
    keys: set[str] = set()
    for binding in TextArea.BINDINGS:
        for key in getattr(binding, "key", "").split(","):
            *mods, base = key.split("+")
            other = {m for m in mods if m != "shift"} if "shift" in mods else {*mods, "shift"}
            for variant in (set(mods), other):
                keys.add("+".join([*sorted(variant, key=MODIFIERS.index), base]))
    return frozenset(keys)


EDITING = _editing_keys()


def normalise_key(name: str) -> str | None:
    """Textual's long form of a key name (`Ctrl+T` is `ctrl+t`, `?` is `question_mark`; `+` is `plus`), or None when it
    is not one: modifiers from `MODIFIERS`, each at most once, then a known key."""
    name = name.strip()
    if name == "+":
        name = "plus"
    elif name.endswith("++") and not name.endswith("+++"):
        name = name[:-2] + "+plus"
    parts = name.lower().split("+")
    if len(name.strip()) != len(name.strip().replace(" ", "")) or not all(parts):
        return None
    *mods, base = parts
    if len(base) == 1 and not base.isalnum():
        base = _character_to_key(base)
    if base not in _BASES or len(set(mods)) != len(mods) or any(m not in MODIFIERS for m in mods):
        return None
    return "+".join([*sorted(mods, key=MODIFIERS.index), base])


def types_text(key: str) -> bool:
    """A key the user types with (alone or with shift): a project may never bind it."""
    *mods, base = key.split("+")
    return set(mods) <= {"shift"} and (base in _PRINTABLE or base in _NAMED)


def key_label(key: str) -> str:
    """A key as the dialogs' own hint lines have always written it (`Esc`, `PageUp`)."""
    names = {"escape": "Esc", "pageup": "PageUp", "pagedown": "PageDown", "home": "Home", "end": "End"}
    return {**names, "left_square_bracket": "[", "right_square_bracket": "]"}.get(key, key)


def close_label(keymap: Keymap, *, with_q: bool) -> str:
    """The keys that close a dialog, `Esc or q`; `q` is only on the viewers that bind it."""
    return " or ".join(key_label(k) for k in keymap.keys_for("dialog.close") if with_q or k != "q")


def _scope(action_id: str) -> str:
    return "dialog" if action_id.startswith(("dialog.", "viewer.")) else "app"




@dataclass(frozen=True)
class Action:
    id: str
    defaults: tuple[str, ...]
    label: str  # the wording of its hint


ACTIONS: tuple[Action, ...] = (
    Action("app.mode", ("tab",), "mode"),
    Action("app.interrupt", ("escape",), "interrupt"),
    Action("app.quit", ("ctrl+c",), "quit"),
    Action("app.terminal", ("ctrl+t",), "terminal"),
    Action("app.focus_chat", ("ctrl+backslash",), "chat"),
    Action("terminal.prev_tab", ("ctrl+pageup",), "previous tab"),
    Action("terminal.next_tab", ("ctrl+pagedown",), "next tab"),
    Action("terminal.close_tab", ("ctrl+w",), "close tab"),
    Action("input.newline", ("ctrl+j", "shift+enter"), "newline"),
    Action("input.paste_image", ("ctrl+v",), "paste image"),
    Action("input.editor", ("ctrl+g",), "editor"),
    Action("chat.page_up", ("pageup",), "scroll up"),
    Action("chat.page_down", ("pagedown",), "scroll down"),
    Action("chat.bottom", ("ctrl+end",), "bottom"),
    Action("chat.find", ("ctrl+f",), "find"),
    Action("chat.copy_found", ("ctrl+y",), "copy"),
    Action("input.queue", ("ctrl+n",), "queue"),
    Action("dialog.close", ("escape", "q"), "close"),
    Action("viewer.page_up", ("pageup",), "scroll up"),
    Action("viewer.page_down", ("pagedown",), "scroll down"),
    Action("viewer.source", ("d",), "source"),  # after the older ones: a key the user gave to one of them stays there
    Action("viewer.files", ("b",), "list"),
    Action("viewer.view", ("v",), "view"),
    Action("viewer.next_change", ("right_square_bracket",), "next change"),
    Action("viewer.prev_change", ("left_square_bracket",), "previous change"),
    Action("viewer.line_down", ("j",), "line down"),
    Action("viewer.line_up", ("k",), "line up"),
    Action("viewer.top", ("home",), "start"),
    Action("viewer.bottom", ("end",), "end"),
)


@dataclass(frozen=True)
class Keymap:
    keys: Mapping[str, tuple[tuple[str, str], ...]]  # action id -> ((key, source), ...), source default|global|project
    warnings: tuple[str, ...]

    def keys_for(self, action_id: str) -> tuple[str, ...]:
        return tuple(key for key, _ in self.keys.get(action_id, ()))

    def textual(self) -> dict[str, str]:
        """What `App.set_keymap` gets: the actions whose keys differ from their defaults (so with no settings nothing
        is applied). `dialog.close` has `q` by default only on the screens that bind it (`dialog.close.q`)."""
        out: dict[str, str] = {}
        for action in ACTIONS:
            keys = self.keys_for(action.id)
            if keys == action.defaults:
                continue
            if action.id == "dialog.close":
                out[action.id] = ",".join(k for k in keys if k != "q") or UNBOUND
                out["dialog.close.q"] = ",".join(keys) or UNBOUND
            else:
                out[action.id] = ",".join(keys) or UNBOUND
        return out


def _shown(text: object) -> str:
    return escape_display(str(text)[:SHOWN])


def _capped(label: str, found: list[str], warnings: list[str]) -> None:
    warnings.extend(found[:MAX_WARNINGS])
    if len(found) > MAX_WARNINGS:
        warnings.append(f"{label}: and {len(found) - MAX_WARNINGS} more warnings")


def _read(raw: object, label: str, warnings: list[str]) -> dict[str, list[str]]:
    """One file's entries: valid action ids with their valid, normalised keys (a repeat once). A bad entry or key is
    one warning and is skipped; an entry with keys but none valid is skipped whole."""
    out: dict[str, list[str]] = {}
    if not isinstance(raw, Mapping):
        return out  # `Prefs` already warned that `tui.keys` is not an object
    found: list[str] = []
    ids = {a.id for a in ACTIONS}
    for action_id, value in raw.items():
        shown = _shown(action_id)
        if action_id not in ids:
            found.append(f"{label}: tui.keys.{shown}: unknown action; ignored")
        elif not isinstance(value, list):
            found.append(f"{label}: tui.keys.{shown}: must be a list of key names; ignored")
        else:
            keys: list[str] = []
            if len(value) > MAX_KEYS:
                found.append(f"{label}: tui.keys.{shown}: more than {MAX_KEYS} keys; the rest are ignored")
            for item in value[:MAX_KEYS]:
                key = normalise_key(item) if isinstance(item, str) else None
                if key is None:
                    found.append(f"{label}: tui.keys.{shown}: '{_shown(item)}' is not a key name; skipped")
                elif key not in keys:
                    keys.append(key)
            if keys or not value:
                out[action_id] = keys
    _capped(label, found, warnings)
    return out


def _restore(action: Action, entries: dict[str, list[tuple[str, str]]], warnings: list[str]) -> None:
    """Give a protected action with no key its defaults that nobody in its scope holds; when every default is held, take
    the first back from its holder, so the two never share a key."""
    scope = _scope(action.id)
    holders = {k: a for a, keys in entries.items() if _scope(a) == scope for k, _ in keys}
    free = [k for k in action.defaults if k not in holders]
    if free:
        warnings.append(f"{GLOBAL_FILE}: tui.keys.{action.id}: no key left; keeping the defaults")
        entries[action.id] = [(k, "default") for k in free]
        return
    key = action.defaults[0]
    other = holders[key]
    clash = f"{GLOBAL_FILE}: tui.keys.{action.id}: '{key}' is also {other}'s; kept for {other}"
    if clash in warnings:
        warnings.remove(clash)
    warnings.append(f"{GLOBAL_FILE}: tui.keys.{action.id}: no key left; took '{key}' back from {other}")
    entries[other] = [(k, src) for k, src in entries[other] if k != key]
    entries[action.id] = [(key, "default")]


def build_keymap(global_keys: object, project_keys: object) -> Keymap:
    """The keys in effect. The global file replaces an action's keys; the project file only adds, and refuses a key
    that types text or is held by another action. `app.interrupt` and `app.quit` always keep a key. A key given to
    two actions of one scope stays with the earlier one (interrupt and quit are looked at first)."""
    warnings: list[str] = []
    entries: dict[str, list[tuple[str, str]]] = {a.id: [(k, "default") for k in a.defaults] for a in ACTIONS}
    for action_id, keys in _read(global_keys, GLOBAL_FILE, warnings).items():
        if not keys and action_id in PROTECTED:
            warnings.append(f"{GLOBAL_FILE}: tui.keys.{action_id}: would leave no key; keeping the defaults")
        else:
            entries[action_id] = [(k, "global") for k in keys]
    order = [*PROTECTED, *(a.id for a in ACTIONS if a.id not in PROTECTED)]
    owner: dict[tuple[str, str], str] = {}
    for action_id in order:
        kept: list[tuple[str, str]] = []
        for key, source in entries[action_id]:
            first = owner.setdefault((_scope(action_id), key), action_id)
            if first == action_id:
                kept.append((key, source))
            else:
                warnings.append(f"{GLOBAL_FILE}: tui.keys.{action_id}: '{key}' is also {first}'s; kept for {first}")
        entries[action_id] = kept
    for _ in PROTECTED:  # taking a key back can leave the other protected action bare, which then takes its own default
        for action in ACTIONS:
            if action.id in PROTECTED and not entries[action.id]:
                _restore(action, entries, warnings)
    held: dict[str, set[str]] = {TEXTUAL_QUIT: {"textual.quit"}}
    for action_id, keys in entries.items():
        for key, _ in keys:
            held.setdefault(key, set()).add(action_id)
    added = _read(project_keys, PROJECT_FILE, warnings)
    for action in ACTIONS:
        for key in added.get(action.id, ()):
            if any(key == k for k, _ in entries[action.id]):
                continue
            if types_text(key):
                reason = "it types text"
            elif key in EDITING:
                reason = "the chat input edits with it"
            elif others := held.get(key, set()) - {action.id}:
                reason = f"{sorted(others)[0]} has it"
            else:
                entries[action.id].append((key, "project"))
                held.setdefault(key, set()).add(action.id)
                continue
            warnings.append(f"{PROJECT_FILE}: tui.keys.{action.id}: '{key}' refused ({reason}); a project may only add other keys")
    return Keymap({k: tuple(v) for k, v in entries.items()}, tuple(warnings))


def describe(keymap: Keymap) -> str:
    """`/keys`: one line per action (`<id>  <key> (<source>), ...`, in table order), then the launch warnings."""
    lines = [
        f"{action.id}  " + (", ".join(f"{escape_display(key)} ({source})" for key, source in keymap.keys[action.id]) or "(no key)")
        for action in ACTIONS
    ]
    if keymap.warnings:
        lines += ["", *(escape_display(w) for w in keymap.warnings)]
    return "\n".join(lines)


DEFAULT = build_keymap(None, None)
