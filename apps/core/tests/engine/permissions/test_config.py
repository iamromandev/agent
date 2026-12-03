"""Settings files: where they are, how they are read (a bad file is an error value, never an exception)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from core.engine.permissions.config import (
    set_top_key,
)


def _write(path: Path, data: object) -> bytes:
    path.parent.mkdir(parents=True, exist_ok=True)
    raw = json.dumps(data).encode()
    path.write_bytes(raw)
    return raw


def _texts(rules: tuple) -> list[str]:
    return [r.text for r in rules]




DEEP = b"[" * 200_000 + b"]" * 200_000


# add_allow


def _allow_list(path: Path) -> list[str]:
    return json.loads(path.read_text())["permissions"]["allow"]






# set_top_key




@pytest.mark.parametrize("content", [b"[1]"])
def test_set_top_key_never_overwrites_a_file_it_cannot_understand(tmp_path: Path, content: bytes) -> None:
    path = tmp_path / "s.json"
    path.write_bytes(content)

    with pytest.raises(ValueError):
        set_top_key(path, "model", "m")

    assert path.read_bytes() == content






