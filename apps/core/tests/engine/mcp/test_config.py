from __future__ import annotations

import json
from pathlib import Path

from core.engine.mcp.config import (
    ServerConfig,
    load_file,
)


def write(path: Path, content: object) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content if isinstance(content, str) else json.dumps(content))
    return path
















# --- remote entries (R1-R3) ---

import pytest  # noqa: E402
from core.engine.mcp.config import check_url  # noqa: E402


def load_one(tmp_path: Path, entry: object) -> tuple[list[ServerConfig], list[str]]:
    loaded = load_file(write(tmp_path / "mcp.json", {"servers": {"r": entry}}), "global")
    return loaded.servers, loaded.warnings




@pytest.mark.parametrize(
    "entry",
    [{"url": "https://x.example/", "command": "x"}],
)
def test_a_bad_remote_entry_is_skipped_with_a_warning(tmp_path: Path, entry: object) -> None:
    servers, warnings = load_one(tmp_path, entry)
    assert servers == []
    assert len(warnings) == 1








@pytest.mark.parametrize(
    ("url", "refused"),
    [("https://example.com/mcp", False)],
)
def test_check_url_applies_the_address_rule(url: str, refused: bool) -> None:
    assert (check_url(url) is not None) is refused






