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


def test_retired_plugin_keys_warn_once_per_file_and_are_ignored(launch: Launch) -> None:
    # Bug caught: a settings file that still names plugins (or the removed formatter/LSP keys) being silently ignored,
    # or warned about once per plugin name instead of once per file.
    launch.write(launch.global_path, plugins={"web": False, "workflows": False}, format={}, lsp={})
    launch.write(launch.project_path, plugins={"memory": False})
    warnings = launch.prepare().warnings
    assert f'{launch.global_path}: "plugins" is no longer read; plugins were removed (see AGENTS.md)' in warnings
    assert f'{launch.project_path}: "plugins" is no longer read; plugins were removed (see AGENTS.md)' in warnings
    assert f'{launch.global_path}: "format" is no longer read; use the hooks/format hook (see AGENTS.md)' in warnings
    assert f'{launch.global_path}: "lsp" is no longer read; use the hooks/check hook (see AGENTS.md)' in warnings
    assert len(warnings) == 4
