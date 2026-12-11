"""`@path` mentions: parsing and expansion into the user message."""

from __future__ import annotations

from pathlib import Path

import pytest
from sdk.guardrails.setup import Guardrails

from engine.mentions import expand_mentions


@pytest.fixture
def ws(tmp_path: Path) -> Path:
    root = tmp_path / "ws"
    root.mkdir()
    return root.resolve()


def guard(ws: Path) -> Guardrails:
    return Guardrails.off(ws)


def run(text: str, ws: Path):
    return expand_mentions(text, ws, guard(ws))


def refused(text: str, ws: Path, reason: str, secret: str | None = None) -> None:
    result = run(text, ws)
    assert [n.reason for n in result.notes] == [reason], result.notes
    assert not result.notes[0].attached
    assert result.text == text
    if secret:
        assert secret not in result.text


