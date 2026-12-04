"""Reading a settings file that may have been written by someone else (a cloned repository)."""

from __future__ import annotations

import json

from sdk.fileio import MAX_FILE_BYTES, read_regular


def parse_json(text: str) -> object:
    """`json.loads`, where every way to fail is a `ValueError` (deep nesting is a `RecursionError` there)."""
    try:
        return json.loads(text)
    except (RecursionError, MemoryError):
        raise ValueError("nested too deeply or too large") from None


__all__ = ["MAX_FILE_BYTES", "parse_json", "read_regular"]
