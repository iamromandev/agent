from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

from engine.fileio import MAX_FILE_BYTES
from engine.mcp.trust import TrustStore

CONTENT = b'{"servers": {"db": {"command": "x"}}}'


def test_forget_says_whether_it_wrote_and_holds_says_whether_a_folder_is_listed(tmp_path: Path) -> None:
    store = TrustStore(tmp_path / "trust.json")
    written = store.trust(tmp_path / "a", CONTENT)
    # Bug caught (AC16): the watch is handed other bytes than the file holds, or the store's format moved.
    entries = {str(tmp_path / "a"): hashlib.sha256(CONTENT).hexdigest()}
    assert written == store.path.read_bytes() == json.dumps(entries, indent=2).encode()
    assert store.holds(tmp_path / "a") and not store.holds(tmp_path / "b")

    assert store.forget(tmp_path / "a") is True
    assert store.forget(tmp_path / "a") is False
    assert not store.holds(tmp_path / "a")
    # Bug caught (AC7): a store the watch takes for unreadable (it reads 1 MiB), so for one that trusts nothing, still
    # trusts here: whoever swaps an entry only has to make the file large.
    store.path.write_text(json.dumps({**entries, "pad": "x" * (1 << 20)}))
    assert not store.is_trusted(tmp_path / "a", CONTENT)


def test_a_store_that_is_or_would_be_too_large_is_never_emptied(tmp_path: Path) -> None:
    # Bug caught (AC19): a store too large to read passes for an empty one, so trusting one folder forgets every other; or
    # one is written that nothing can read again; or a revocation is refused because the rewrite is longer.
    store = TrustStore(tmp_path / "trust.json")
    entry = {str(tmp_path / "a"): "x"}

    def compact(size: int) -> bytes:
        room = size - len(json.dumps({**entry, "pad": ""}, separators=(",", ":")))
        return json.dumps({**entry, "pad": "x" * room}, separators=(",", ":")).encode()

    for size, reason in ((MAX_FILE_BYTES + 1, "is larger than"), (MAX_FILE_BYTES, "would be larger than")):
        before = compact(size)
        store.path.write_bytes(before)
        with pytest.raises(OSError, match=reason) as refused:
            store.trust(tmp_path / "b", CONTENT)
        assert str(store.path) in str(refused.value) and str(MAX_FILE_BYTES) in str(refused.value)
        assert store.path.read_bytes() == before and list(tmp_path.iterdir()) == [store.path]
    assert store.forget(tmp_path / "a") and not store.holds(tmp_path / "a")
    store.path.write_bytes(b"{")  # corrupt, but it fits: overwritten
    store.trust(tmp_path / "b", CONTENT)
    assert store.is_trusted(tmp_path / "b", CONTENT)
