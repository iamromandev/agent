"""Reading a settings file that may have been written by someone else (a cloned repository)."""

from __future__ import annotations

from sdk.fileio import MAX_FILE_BYTES, parse_json, read_regular

__all__ = ["MAX_FILE_BYTES", "parse_json", "read_regular"]
