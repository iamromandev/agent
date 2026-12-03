"""`prepare` and `Rules`: what a launch reads, which project rules are active, and what `/permissions` says."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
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


def _allow(rules: Rules, tool: str, **args: object) -> str | None:
    verdict = rules.allow(tool, args, None)
    return verdict.rule.text if verdict else None


def _deny(rules: Rules, tool: str, **args: object) -> str | None:
    verdict = rules.deny(tool, args, None)
    return verdict.rule.text if verdict else None














# Always here


def _saved(launch: Launch) -> dict:
    return json.loads(launch.project_path.read_text())








def test_a_symlinked_project_file_is_not_written_through(launch: Launch, tmp_path: Path) -> None:
    real = tmp_path / "real.json"
    before = launch.write(real, allow=["bash(x)"])
    launch.project_path.parent.mkdir(parents=True)
    launch.project_path.symlink_to(real)
    rules = launch.prepare().rules

    with pytest.raises(OSError, match="symlink"):
        rules.save_project("bash(ls)")

    assert real.read_bytes() == before


# save_project_key: the model choice must not cost the project its trust






# text from the project file is escaped wherever it is shown






# a valued rule for a tool without a key argument


KEYS = {"bash": "command", "web_fetch": "url", "read": None, "write": None, "edit": None}




HOOKS = {"hooks": {"PreToolUse": [{"command": "echo hi"}]}}




def _fake_ty(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, present: bool = True) -> None:
    bin_dir = tmp_path / "pbin"
    bin_dir.mkdir()
    if present:
        (bin_dir / "ty").write_text("#!/bin/sh\n")
        (bin_dir / "ty").chmod(0o755)
    monkeypatch.setenv("PATH", str(bin_dir))






def _node_prettier(workspace: Path, body: str = "#!/bin/sh\n") -> Path:
    local = workspace / "node_modules" / ".bin" / "prettier"
    local.parent.mkdir(parents=True, exist_ok=True)
    local.write_text(body)
    local.chmod(0o755)
    (workspace / ".prettierrc").write_text("{}")
    return local






