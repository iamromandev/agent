"""`prepare` and `Rules`: what a launch reads, which project rules are active, and what `/permissions` says."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from engine.mcp.trust import TrustStore
from engine.permissions.config import project_settings_path
from engine.permissions.setup import prepare


class Launch:
    def __init__(self, tmp_path: Path) -> None:
        self.workspace = tmp_path / "ws"
        self.workspace.mkdir()
        self.global_path = tmp_path / "config" / "settings.json"
        self.store = TrustStore(tmp_path / "data" / "permission-trust.json")
        self.project_path = project_settings_path(self.workspace)

    def write(self, path: Path, allow: object = None, deny: object = None, **extra: object) -> bytes:
        path.parent.mkdir(parents=True, exist_ok=True)
        permissions = {k: v for k, v in (("allow", allow), ("deny", deny)) if v is not None}
        raw = json.dumps({"permissions": permissions, **extra}).encode()
        path.write_bytes(raw)
        return raw

    def project(self, allow: list[str] | None = None, deny: list[str] | None = None) -> bytes:
        return self.write(self.project_path, allow, deny)

    def prepare(self):
        return prepare(self.workspace, self.global_path, self.store)


@pytest.fixture
def launch(tmp_path: Path) -> Launch:
    return Launch(tmp_path)


# Always here


def test_a_symlinked_project_file_is_not_written_through(launch: Launch, tmp_path: Path) -> None:
    real = tmp_path / "real.json"
    before = launch.write(real, allow=["bash(x)"])
    launch.project_path.parent.mkdir(parents=True)
    launch.project_path.symlink_to(real)
    rules = launch.prepare().rules

    with pytest.raises(OSError, match="symlink"):
        rules.save_project("bash(ls)")

    assert real.read_bytes() == before
