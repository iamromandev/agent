"""`ConfigGuard.react`: what the agent does when the config watch reports a change (rules, stores, MCP, marker)."""

from __future__ import annotations

import asyncio
import json
import threading
from collections.abc import Mapping, Sequence
from pathlib import Path

import pytest

from engine.configguard import ConfigGuard, GlobalMarker
from engine.configwatch import Cause, ConfigWatch, WatchedSet
from engine.mcp.trust import TrustStore
from engine.permissions.config import project_settings_path
from engine.permissions.setup import Rules, prepare
from engine.plugins import Plugins


class FakeMcp:
    """The hub's side of a revoke: `withdraw` (synchronous) and `stop` (on the loop), recorded with their threads."""

    def __init__(self) -> None:
        self.names = {"p": "project", "g": "global"}
        self.withdrawn: list[tuple[list[str], str]] = []
        self.stopped: list[tuple[list[str], str]] = []
        self.stop_threads: list[threading.Thread] = []
        self.loop: asyncio.AbstractEventLoop | None = None
        self.fail = False

    def sources(self) -> Mapping[str, str]:
        return self.names

    def oauth_servers(self) -> list[str]:
        return ["r"]  # a remote server that logs in with OAuth

    def withdraw(self, names: Sequence[str], reason: str) -> list[str]:
        if self.fail:
            raise RuntimeError("hub broken")
        self.withdrawn.append((list(names), reason))
        return list(names)

    async def stop(self, names: Sequence[str], reason: str) -> None:
        self.stop_threads.append(threading.current_thread())
        self.stopped.append((list(names), reason))


class Env:
    def __init__(self, tmp_path: Path) -> None:
        self.tmp = tmp_path
        self.workspace = tmp_path / "ws"
        (self.workspace / ".agent").mkdir(parents=True)
        self.xdg = {"XDG_CONFIG_HOME": str(tmp_path / "config"), "XDG_DATA_HOME": str(tmp_path / "data")}
        self.config = tmp_path / "config" / "agent"
        self.data = tmp_path / "data" / "agent"
        self.perm_store = TrustStore(self.data / "permission-trust.json")
        self.mcp_store = TrustStore(self.data / "mcp-trust.json")
        self.marker = GlobalMarker(self.data / "config-changed.json")
        self.mcp = FakeMcp()
        self.stopped = self.mcp.stopped
        self.sources = self.mcp.names
        self.warnings: list[str] = []

    def rules(self) -> Rules:
        self.config.mkdir(parents=True, exist_ok=True)
        project_settings_path(self.workspace).write_text(json.dumps({"permissions": {"allow": ["bash(ls)"]}}))
        rules = prepare(self.workspace, self.config / "settings.json", self.perm_store).rules
        rules.trust_project()
        return rules

    def guard(self, rules: Rules, plugins: Plugins | None = None) -> ConfigGuard:
        guard = ConfigGuard(
            self.workspace,
            rules,
            self.mcp,
            [self.perm_store, self.mcp_store],
            self.marker,
            home=self.tmp / "home",
            plugins=plugins,
        )
        guard.listeners.append(self.warnings.append)
        return guard

    def watch(self, guard: ConfigGuard) -> ConfigWatch:
        watch = ConfigWatch(WatchedSet.for_run(self.workspace, self.xdg, self.tmp / "home"), guard.react)
        guard.bind(watch)
        return watch


@pytest.fixture
def env(tmp_path: Path) -> Env:
    return Env(tmp_path)


async def test_a_marker_that_is_removed_by_a_command_is_written_again(env: Env) -> None:
    env.marker.write(["old"])
    guard = env.guard(env.rules())
    watch = env.watch(guard)

    (env.data / "config-changed.json").unlink()
    watch.check(Cause.background())

    assert env.marker.exists()
    assert "marker" in env.warnings[0]


