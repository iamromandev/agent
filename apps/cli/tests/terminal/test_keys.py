"""Turning Textual key names into the bytes a terminal program expects."""

from __future__ import annotations

import pytest

from src.terminal.keys import encode


@pytest.mark.parametrize(
    ("key", "character", "expected"),
    [("home", None, b"\x1b[H")],
)
def test_a_key_is_encoded_as_a_terminal_would_send_it(key: str, character: str | None, expected: bytes) -> None:
    assert encode(key, character, app_cursor=False) == expected
