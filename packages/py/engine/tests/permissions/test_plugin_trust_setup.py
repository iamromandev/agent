"""`prepare(plugin_trust=)`: what plugins say their settings need, hashed into the project trust like formatters."""

from __future__ import annotations

import json
from collections.abc import Mapping
from pathlib import Path

import pytest
from sdk.plugins import TrustItems, TrustNeeds

from engine.mcp.trust import TrustStore
from engine.permissions.config import project_settings_path
from engine.permissions.setup import prepare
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


def _items(*lines: str) -> TrustItems:
    return TrustItems(lines, ("widget", "widgets"), "widgets")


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
    _write(ws, {"permissions": {"allow": ["bash(ls)"]}, "widgets": True, "format": True, "lsp": True})
    store = TrustStore(tmp_path / "data" / "trust.json")
    prepare(ws, tmp_path / "cfg" / "s.json", store).rules.trust_project()
    first = prepare(ws, tmp_path / "cfg" / "s.json", store)
    assert first.rules.project_trusted  # allow rules alone stay trusted with no plugin items
    # The removed plugins' keys: one launch warning each, nothing else.
    path = project_settings_path(ws)
    assert f'{path}: "format" is no longer read; use the hooks/format hook (see AGENTS.md)' in first.warnings
    assert f'{path}: "lsp" is no longer read; use the hooks/check hook (see AGENTS.md)' in first.warnings

    after = prepare(ws, tmp_path / "cfg" / "s.json", store, plugin_trust=lambda g, p: [("w", needs())])

    assert not after.rules.project_trusted and after.rules.pending_trust
