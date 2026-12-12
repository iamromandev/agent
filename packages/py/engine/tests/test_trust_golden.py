"""Golden test: the exact bytes `prepare` hands to the trust store. They are the project settings file's own bytes,
as they were before the plugin system existed and again after its removal, so a project whose trust involved no plugin
items stays trusted. (A project whose trust included formatter or LSP items is asked once more: expected; workflows only ever added global items.)"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

from engine.mcp.trust import TrustStore
from engine.permissions.setup import prepare


class RecordingStore:
    """A trust store that trusts nothing and records every byte string it is asked about or told to trust."""

    def __init__(self, tmp: Path) -> None:
        self.path = tmp / "data" / "permission-trust.json"
        self.asked: list[bytes] = []
        self.trusted: list[bytes] = []

    def inside(self, workspace: Path) -> bool:
        return False

    def is_trusted(self, workspace: Path, content: bytes) -> bool:
        self.asked.append(content)
        return False

    def trust(self, workspace: Path, content: bytes) -> None:
        self.trusted.append(content)


def test_the_hashed_bytes_are_exactly_the_project_settings_file(tmp_path: Path) -> None:
    # Bug caught: anything appended to (or framed around) the bytes would silently re-ask every trusted project.
    ws = tmp_path / "ws"
    (ws / ".agent").mkdir(parents=True)
    raw = json.dumps({"permissions": {"allow": ["bash(ls)"]}, "hooks": {"Stop": [{"command": "true"}]}}).encode()
    (ws / ".agent" / "settings.json").write_bytes(raw)
    store = RecordingStore(tmp_path)

    setup = prepare(ws, tmp_path / "cfg" / "settings.json", store)  # ty: ignore[invalid-argument-type]
    assert not setup.rules.project_trusted
    setup.rules.trust_project()

    assert store.asked == [raw]
    assert store.trusted == [raw]


def test_an_entry_written_by_the_previous_release_still_trusts_the_project(tmp_path: Path) -> None:
    # Bug caught: a changed digest or key format would make every already-trusted project ask again after the upgrade.
    ws = tmp_path / "ws"
    (ws / ".agent").mkdir(parents=True)
    raw = json.dumps({"permissions": {"allow": ["bash(ls)"]}, "hooks": {"Stop": [{"command": "true"}]}}).encode()
    (ws / ".agent" / "settings.json").write_bytes(raw)
    path = tmp_path / "data" / "permission-trust.json"
    path.parent.mkdir()
    path.write_text(json.dumps({str(ws): hashlib.sha256(raw).hexdigest()}))  # {workspace: sha256 hex of the file's bytes}

    setup = prepare(ws, tmp_path / "cfg" / "settings.json", TrustStore(path))

    assert setup.rules.project_trusted
    assert not setup.rules.untrusted_allow
    assert setup.rules.allow("bash", {"command": "ls"}, "command") is not None
