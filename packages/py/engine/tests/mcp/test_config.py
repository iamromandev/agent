from __future__ import annotations

import json
from pathlib import Path

from engine.mcp.config import check_url, load_file


def test_check_url_applies_the_address_rule() -> None:
    # Bug caught: a credential in the URL, or plain http to a non-loopback host, is accepted for a remote server.
    cases = {
        "https://example.com/mcp": False,
        "http://127.0.0.1:8000/mcp": False,
        "http://localhost/mcp": False,
        "http://[::1]:8000/mcp": False,
        "http://example.com/mcp": True,
        "http://127.evil.com/mcp": True,
        "https://user:pw@example.com/mcp": True,
        "ftp://example.com/mcp": True,
    }
    wrong = {url: refused for url, refused in cases.items() if (check_url(url) is not None) is not refused}
    assert not wrong, wrong


def test_a_server_timeout_must_be_a_positive_finite_number(tmp_path: Path) -> None:
    # Bug caught: a bad "timeout" (0, negative, string, bool, NaN) is kept, or drops the whole server instead of warning.
    good = {"a": {"command": "x", "timeout": 5}, "b": {"url": "https://e.com/m", "timeout": 2.5}, "c": {"command": "x"}}
    bad = {"d": 0, "e": -1, "f": "9", "g": True, "h": float("nan")}
    entries = {**good, **{k: {"command": "x", "timeout": v} for k, v in bad.items()}}
    path = tmp_path / "mcp.json"
    path.write_text(json.dumps({"servers": entries}))
    loaded = load_file(path, "global")
    assert {s.name: s.timeout for s in loaded.servers} == {
        "a": 5, "b": 2.5, "c": None, "d": None, "e": None, "f": None, "g": None, "h": None,
    }
    assert len(loaded.warnings) == len(bad)
    assert all('"timeout" must be a number greater than 0; using AGENT_MCP_TIMEOUT' in w for w in loaded.warnings)
