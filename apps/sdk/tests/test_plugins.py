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
