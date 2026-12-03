"""The message queue model: entries and merging (no UI)."""

from __future__ import annotations

from core.host.queue import Queued, merge


def _q(text: str) -> Queued:
    return Queued(text, text, None)








def test_merge_of_one_plain_message_has_no_label() -> None:
    assert merge([_q("a")]).label is None
