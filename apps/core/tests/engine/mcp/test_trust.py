from __future__ import annotations

from pathlib import Path

from core.engine.mcp.trust import TrustStore

CONTENT = b'{"servers": {"db": {"command": "x"}}}'






def test_forget_says_whether_it_wrote_and_holds_says_whether_a_folder_is_listed(tmp_path: Path) -> None:
    store = TrustStore(tmp_path / "trust.json")
    store.trust(tmp_path / "a", CONTENT)
    assert store.holds(tmp_path / "a") and not store.holds(tmp_path / "b")

    assert store.forget(tmp_path / "a") is True
    assert store.forget(tmp_path / "a") is False
    assert not store.holds(tmp_path / "a")






