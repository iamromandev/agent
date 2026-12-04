"""`prepare(plugin_trust=)`: what plugins say their settings need, hashed into the project trust like formatters."""

from __future__ import annotations

import json
from collections.abc import Mapping
from pathlib import Path

import pytest
from sdk.plugins import TrustItems, TrustNeeds
from src.mcp.trust import TrustStore
from src.permissions.config import project_settings_path
from src.permissions.setup import prepare

from tests.test_trust_golden import RecordingStore

ITEMS = TrustItems(("widget a",), ("widget", "widgets"), "widgets")


def needs(project: bool = True, evidence: bytes = b"") -> TrustNeeds:
    return TrustNeeds(ITEMS if project else None, None, evidence)


def _rec(name: str, lines: tuple[str, ...], evidence: bytes) -> bytes:
    """The framed record the engine hashes for one plugin (written out here so a change of format is noticed)."""

    def field(data: bytes) -> bytes:
        return len(data).to_bytes(8, "big") + data

    out = b"\x00agent-plugin\x00" + field(name.encode()) + len(lines).to_bytes(8, "big")
    return out + b"".join(field(line.encode()) for line in lines) + field(evidence)


@pytest.fixture
def ws(tmp_path: Path) -> Path:
    root = tmp_path / "ws"
    (root / ".agent").mkdir(parents=True)
    return root


def _write(ws: Path, data: object) -> bytes:
    raw = json.dumps(data).encode()
    project_settings_path(ws).write_bytes(raw)
    return raw


def test_a_plugin_item_alone_makes_the_project_file_wait_for_trust(tmp_path: Path, ws: Path) -> None:
    raw = _write(ws, {"widgets": True})
    store = TrustStore(tmp_path / "data" / "trust.json")
    seen: list[tuple[Mapping | None, Mapping | None]] = []

    def plugin_trust(global_data: Mapping | None, project_data: Mapping | None):
        seen.append((global_data, project_data))
        return [("w", needs())]

    setup = prepare(ws, tmp_path / "cfg" / "settings.json", store, plugin_trust=plugin_trust)

    assert seen == [(None, {"widgets": True})]  # called once, with both files' parsed objects
    assert setup.plugin_trust == (("w", needs()),)
    assert not setup.rules.project_trusted and setup.rules.pending_trust
    setup.rules.trust_project()
    again = prepare(ws, tmp_path / "cfg" / "settings.json", store, plugin_trust=plugin_trust)
    assert again.rules.project_trusted and not again.rules.pending_trust
    assert store.is_trusted(ws, raw + _rec("w", ("widget a",), b""))


def test_the_permissions_listing_says_untrusted_for_a_plugin_only_file(tmp_path: Path, ws: Path) -> None:
    _write(ws, {"permissions": {"deny": ["bash(rm)"]}})
    setup = prepare(ws, tmp_path / "cfg" / "s.json", TrustStore(tmp_path / "t.json"), plugin_trust=lambda g, p: [("w", needs())])
    assert setup.rules.listing()[-1] == "project file: untrusted"


def test_plugin_evidence_alone_is_trusted_with_no_settings_file(tmp_path: Path, ws: Path) -> None:
    store = RecordingStore(tmp_path)
    setup = prepare(ws, tmp_path / "cfg" / "s.json", store, plugin_trust=lambda g, p: [("w", needs(evidence=b"EV"))])  # ty: ignore[invalid-argument-type]
    assert store.asked == [_rec("w", ("widget a",), b"EV")] and not setup.rules.project_trusted

    setup.rules.trust_project()

    assert store.trusted == [_rec("w", ("widget a",), b"EV")]


def test_plugin_evidence_without_items_asks_nothing(tmp_path: Path, ws: Path) -> None:
    _write(ws, {})
    store = RecordingStore(tmp_path)
    setup = prepare(ws, tmp_path / "cfg" / "s.json", store, plugin_trust=lambda g, p: [("w", needs(project=False, evidence=b"EV"))])  # ty: ignore[invalid-argument-type]
    assert setup.rules.project_trusted and not setup.rules.pending_trust
    assert store.asked == []


def test_the_hashed_bytes_are_raw_then_each_plugins_record_in_name_order(tmp_path: Path, ws: Path) -> None:
    raw = _write(ws, {"widgets": True})
    store = RecordingStore(tmp_path)

    def plugin_trust(g: Mapping | None, p: Mapping | None):
        return [("b", needs(project=False, evidence=b"<B>")), ("a", needs(evidence=b"<A>"))]

    setup = prepare(ws, tmp_path / "cfg" / "s.json", store, plugin_trust=plugin_trust)  # ty: ignore[invalid-argument-type]
    setup.rules.trust_project()

    expected = raw + _rec("a", ("widget a",), b"<A>") + _rec("b", (), b"<B>")
    assert store.asked == [expected] and store.trusted == [expected]


def test_always_here_after_trust_writes_the_same_combined_evidence(tmp_path: Path, ws: Path) -> None:
    _write(ws, {})
    store = RecordingStore(tmp_path)
    setup = prepare(ws, tmp_path / "cfg" / "s.json", store, plugin_trust=lambda g, p: [("w", needs(evidence=b"EV"))])  # ty: ignore[invalid-argument-type]
    setup.rules.trust_project()
    store.trusted.clear()

    setup.rules.save_project("bash(ls)")

    new = project_settings_path(ws).read_bytes()
    assert store.trusted == [new + _rec("w", ("widget a",), b"EV")]


def test_plugin_project_items_with_no_file_and_no_evidence_still_need_trust(tmp_path: Path, ws: Path) -> None:
    # Bug caught: a plugin's project items skipping the prompt because there is no file and no evidence (fail open).
    store = RecordingStore(tmp_path)
    setup = prepare(ws, tmp_path / "cfg" / "s.json", store, plugin_trust=lambda g, p: [("w", needs())])  # ty: ignore[invalid-argument-type]

    assert not project_settings_path(ws).exists()
    assert not setup.rules.project_trusted and setup.rules.pending_trust

    setup.rules.trust_project()

    assert store.trusted == [_rec("w", ("widget a",), b"")]


# --- the framed plugin record ----------------------------------------------------------------------------------------


def _asked(tmp_path: Path, ws: Path, contributions: list) -> bytes:
    store = RecordingStore(tmp_path)
    prepare(ws, tmp_path / "cfg" / "s.json", store, plugin_trust=lambda g, p: contributions)  # ty: ignore[invalid-argument-type]
    assert len(store.asked) == 1
    return store.asked[0]


def _items(*lines: str) -> TrustItems:
    return TrustItems(lines, ("widget", "widgets"), "widgets")


def test_plugin_records_differ_by_plugin_by_item_list_and_by_evidence_split(tmp_path: Path, ws: Path) -> None:
    # Bug caught: unframed concatenation, so a moved boundary or another plugin's name hashes to the same bytes.
    def one(name: str, lines: tuple[str, ...], ev: bytes = b"") -> bytes:
        return _asked(tmp_path, ws, [(name, TrustNeeds(_items(*lines), None, ev))])

    assert one("a", ("x",)) != one("b", ("x",))
    assert one("a", ("x",)) != one("a", ("x", "y"))
    assert one("a", ("xy",)) != one("a", ("x", "y"))
    assert one("a", ("x",), b"ev") != one("a", ("x",), b"e")
    split_1 = _asked(tmp_path, ws, [("a", needs(evidence=b"x")), ("b", needs(evidence=b"yz"))])
    split_2 = _asked(tmp_path, ws, [("a", needs(evidence=b"xy")), ("b", needs(evidence=b"z"))])
    assert split_1 != split_2


def test_the_app_and_the_daemon_hash_one_function_of_the_contributions(tmp_path: Path, ws: Path) -> None:
    raw = _write(ws, {"widgets": True})
    contributions = [("b", needs(evidence=b"B")), ("a", needs())]
    got = _asked(tmp_path, ws, contributions)
    assert got == _asked(tmp_path, ws, list(reversed(contributions)))  # name order, whatever the order given
    assert got.startswith(raw + b"\x00agent-plugin\x00")


def test_trust_for_one_plugins_items_covers_neither_another_plugin_nor_changed_items(tmp_path: Path, ws: Path) -> None:
    # Bug caught: an empty-evidence plugin hashing b"", so any plugin's items match a stored empty trust.
    store = TrustStore(tmp_path / "data" / "trust.json")

    def setup(name: str, line: str):
        item = TrustNeeds(_items(line))
        return prepare(ws, tmp_path / "cfg" / "s.json", store, plugin_trust=lambda g, p: [(name, item)])

    setup("a", "widget a").rules.trust_project()
    assert setup("a", "widget a").rules.project_trusted
    assert not setup("b", "widget a").rules.project_trusted
    assert not setup("a", "widget changed").rules.project_trusted


def test_a_trusted_settings_file_asks_again_when_a_new_plugin_lists_items_from_it(tmp_path: Path, ws: Path) -> None:
    # Bug caught: the plugin's items showing in the prompt while the old trust entry (the file's bytes) still matches.
    _write(ws, {"permissions": {"allow": ["bash(ls)"]}, "widgets": True})
    store = TrustStore(tmp_path / "data" / "trust.json")
    prepare(ws, tmp_path / "cfg" / "s.json", store).rules.trust_project()
    assert prepare(ws, tmp_path / "cfg" / "s.json", store).rules.project_trusted

    after = prepare(ws, tmp_path / "cfg" / "s.json", store, plugin_trust=lambda g, p: [("w", needs())])

    assert not after.rules.project_trusted and after.rules.pending_trust


def test_a_command_line_with_the_two_space_env_note_passes_the_plugin_line_check() -> None:
    # Bug caught: rejecting the two-space join of a command and its `(env: ...)` note (the format plugin's lines).
    from src.plugins import _checked_items

    line = "format p: prettier --x  (env: A)"
    assert _checked_items(_items(line)) is not None


def test_three_spaces_ansi_and_bidi_lines_still_fail() -> None:
    from src.plugins import _checked_items

    for bad in ("a   b", "a\x1b[31m", "a\u202eb"):
        with pytest.raises(ValueError):
            _checked_items(_items(bad))


def test_keys_are_hashed_instead_of_the_shown_lines_when_given(tmp_path: Path, ws: Path) -> None:
    # Bug caught: hashing the prompt lines when the plugin gave environment-independent keys (trust then depends on PATH).
    def one(lines: tuple[str, ...], keys: tuple[str, ...] | None) -> bytes:
        items = TrustItems(lines, ("widget", "widgets"), "widgets", keys=keys)
        return _asked(tmp_path, ws, [("a", TrustNeeds(items, None, b"ev"))])

    assert one(("/x/bin/fmt a",), ("fmt a",)) == one(("/y/bin/fmt a",), ("fmt a",))  # the shown lines do not matter
    assert one(("fmt a",), ("fmt a",)) != one(("fmt a",), ("fmt b",))  # the keys do
    assert one(("fmt a",), ("fmt a",)).endswith(_rec("a", ("fmt a",), b"ev"))  # same frame as lines
    assert one(("fmt a",), None).endswith(_rec("a", ("fmt a",), b"ev"))  # no keys: the lines, as before


def test_a_keys_tuple_that_does_not_match_the_lines_fails_the_plugin() -> None:
    from src.plugins import _checked_items

    for bad in (("a",), ("a", "b", "c"), ["a", "b"], ("a", 2), ("a", "b\x1b[31m"), ("a", "b   c")):
        with pytest.raises((TypeError, ValueError)):
            _checked_items(TrustItems(("x", "y"), ("widget", "widgets"), "widgets", keys=bad))  # ty: ignore[invalid-argument-type]
    assert _checked_items(TrustItems(("x", "y"), ("widget", "widgets"), "widgets", keys=("a", "b"))) is not None
