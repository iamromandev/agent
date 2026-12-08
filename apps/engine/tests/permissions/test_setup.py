"""`prepare` and `Rules`: what a launch reads, which project rules are active, and what `/permissions` says."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from src.mcp.trust import TrustStore
from src.permissions.config import project_settings_path
from src.permissions.setup import Rules, prepare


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


# save_project_key: the model choice must not cost the project its trust


# text from the project file is escaped wherever it is shown


# a valued rule for a tool without a key argument


def test_a_valued_multi_edit_rule_warns_at_launch_and_names_the_rule(launch: Launch) -> None:
    # Bug caught: a valued rule for `multi_edit` (no key argument) applying silently instead of warning.
    from src.permissions.setup import tool_keys
    from src.tools.fs import MultiEditTool

    launch.project(allow=["multi_edit(x)"])
    setup = prepare(launch.workspace, launch.global_path, launch.store, tool_keys([MultiEditTool()]))

    assert any("multi_edit(x)" in warning and "never applies" in warning for warning in setup.warnings)
