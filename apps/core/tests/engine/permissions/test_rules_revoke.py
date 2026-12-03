"""`Rules.revoke_project` and `disable_global`: the switches the config watch flips for the rest of a run."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from core.engine.configwatch import TrustRevoked
from core.engine.mcp.trust import TrustStore
from core.engine.permissions.config import project_settings_path
from core.engine.permissions.setup import Rules, prepare


class Launch:
    def __init__(self, tmp_path: Path) -> None:
        self.workspace = tmp_path / "ws"
        self.workspace.mkdir()
        self.global_path = tmp_path / "config" / "settings.json"
        self.store = TrustStore(tmp_path / "data" / "permission-trust.json")
        self.project_path = project_settings_path(self.workspace)

    def write(self, path: Path, allow: list[str] | None = None, deny: list[str] | None = None) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        permissions = {k: v for k, v in (("allow", allow), ("deny", deny)) if v is not None}
        path.write_text(json.dumps({"permissions": permissions}))

    def rules(self) -> Rules:
        return prepare(self.workspace, self.global_path, self.store).rules


@pytest.fixture
def launch(tmp_path: Path) -> Launch:
    return Launch(tmp_path)


def _allowed(rules: Rules, command: str) -> bool:
    return rules.allow("bash", {"command": command}, None) is not None


def test_enable_global_is_refused_after_the_watch_switched_global_off(launch: Launch) -> None:
    launch.write(launch.global_path, allow=["bash(ls)"])
    rules = launch.rules()
    rules.disable_global(until_trusted=True)
    rules.disable_global()  # a change seen during the run

    with pytest.raises(TrustRevoked):
        rules.enable_global()

    assert rules.global_active is False and not _allowed(rules, "ls")
