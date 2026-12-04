from __future__ import annotations

from sdk.text import visible


def test_visible_escapes_odd_characters_and_writes_out_space_runs() -> None:
    assert visible("a\x1bb") == "a\\x1bb"
    assert visible("a  b") == "a" + chr(0x2420) + chr(0xD7) + "2b"
    assert visible("a b") == "a b"
