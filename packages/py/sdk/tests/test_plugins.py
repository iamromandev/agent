from __future__ import annotations

import dataclasses
from pathlib import Path

import pytest

from sdk.guardrails.setup import Guardrails
from sdk.plugins import PluginContext, WatchReply


def test_own_write_default_is_a_usable_no_op(tmp_path: Path) -> None:
    # A context built without `own_write` (old callers, tests) must still give a plugin a working context manager.
    ctx = PluginContext(None, Guardrails.off(tmp_path), tmp_path)
    with ctx.own_write([tmp_path / "x"]):
        pass


def test_watch_reply_is_frozen() -> None:
    reply = WatchReply(alone="a", clause="b")
    with pytest.raises(dataclasses.FrozenInstanceError):
        setattr(reply, "alone", "c")  # noqa: B010


def test_trust_gates_of_a_bare_context_fail_closed(tmp_path: Path) -> None:
    ctx = PluginContext(None, Guardrails.off(tmp_path), tmp_path)
    assert ctx.project_trusted() is False
    assert ctx.global_active() is False


def test_trust_types_default_to_nothing() -> None:
    from sdk.plugins import AfterWrite, TrustItems, TrustNeeds

    needs = TrustNeeds()
    assert needs.project is None and needs.global_items is None and needs.evidence == b""
    items = TrustItems(("a",), ("formatter", "formatters"), "formatters")
    assert items.header == "" and items.footer == ""
    after = AfterWrite()
    assert after.notes == () and after.changed is False
    with pytest.raises(dataclasses.FrozenInstanceError):
        setattr(items, "plural", "x")  # noqa: B010
