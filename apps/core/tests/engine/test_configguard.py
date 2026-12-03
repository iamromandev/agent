"""`ConfigGuard.react`: what the agent does when the config watch reports a change (rules, stores, MCP, marker)."""

from __future__ import annotations

import asyncio
import json
import os
import threading
from collections.abc import Mapping, Sequence
from pathlib import Path

import pytest
from core.engine.configguard import ConfigGuard, GlobalMarker
from core.engine.configwatch import Cause, ConfigWatch, WatchedSet
from core.engine.format.config import FormatSetup, FormatterSpec
from core.engine.format.runner import FormatHub
from core.engine.guardrails.setup import Guardrails
from core.engine.lsp.config import LspSetup, ServerSpec
from core.engine.lsp.hub import LspHub
from core.engine.mcp.trust import TrustStore
from core.engine.permissions.config import project_settings_path
from core.engine.permissions.setup import Rules, prepare
from core.testing.helpers import assert_all_gone
from core.testing.lsp_fakes import fake_lsp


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

    def guard(self, rules: Rules, lsp: LspHub | None = None, format: FormatHub | None = None) -> ConfigGuard:
        guard = ConfigGuard(
            self.workspace,
            rules,
            self.mcp,
            [self.perm_store, self.mcp_store],
            self.marker,
            home=self.tmp / "home",
            lsp=lsp,
            format=format,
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


def _allowed(rules: Rules) -> bool:
    return rules.allow("bash", {"command": "ls"}, None) is not None
















async def test_a_marker_that_is_removed_by_a_command_is_written_again(env: Env) -> None:
    env.marker.write(["old"])
    guard = env.guard(env.rules())
    watch = env.watch(guard)

    (env.data / "config-changed.json").unlink()
    watch.check(Cause.background())

    assert env.marker.exists()
    assert "marker" in env.warnings[0]




























def test_the_marker_reads_back_its_time_and_files(env: Env) -> None:
    assert env.marker.read() is None

    env.marker.write(["~/.config/agent/settings.json", "~/.config/agent/mcp.json"])
    info = env.marker.read()

    assert info is not None
    assert info.files == ("~/.config/agent/settings.json", "~/.config/agent/mcp.json")
    assert info.at is not None and info.at.tzinfo is not None




def _global_rules(env: Env, allow: list[str]) -> Rules:
    env.config.mkdir(parents=True, exist_ok=True)
    (env.config / "settings.json").write_text(json.dumps({"permissions": {"allow": allow}}))
    return prepare(env.workspace, env.config / "settings.json", env.perm_store).rules


























def _hub(env: Env, monkeypatch: pytest.MonkeyPatch) -> tuple[LspHub, Path]:
    dump = env.tmp / "dump.jsonl"
    monkeypatch.setenv("FAKE_LSP_DUMP", str(dump))
    (env.tmp / "bin").mkdir(exist_ok=True)
    specs = tuple(
        ServerSpec(name, str(fake_lsp(env.tmp / "bin", name)), (), frozenset({".py"}), {}, source)
        for name, source in (("proj", "project"), ("glob", "global"))
    )
    hub = LspHub(LspSetup(True, False, specs, ()), env.workspace, dict(os.environ), wait=3, start_wait=5, max_lines=20)
    return hub, dump


async def _run_both(hub: LspHub, env: Env, dump: Path) -> tuple[int, int]:
    """The pids of the project server and the global one (the table order is the order they first appear)."""
    for text in ("x\n", "y\n"):
        await hub.block(env.workspace / "a.py", text, lambda e: None, 10_000)
    found = list(dict.fromkeys(json.loads(x)["pid"] for x in dump.read_text().splitlines()))
    assert len(found) == 2
    return found[0], found[1]




async def test_ac10_a_global_settings_change_stops_the_global_lsp_servers_only(
    env: Env, monkeypatch: pytest.MonkeyPatch
) -> None:
    hub, dump = _hub(env, monkeypatch)
    guard = env.guard(env.rules(), lsp=hub)
    watch = env.watch(guard)
    proj_pid, glob_pid = await _run_both(hub, env, dump)

    (env.config / "settings.json").write_text("{}")
    watch.check(Cause.background())
    await guard.settle()
    await assert_all_gone(glob_pid)  # right after the reaction, not at close()
    os.kill(proj_pid, 0)  # the project server is still alive

    states = {row[0]: row[2:4] for row in hub.listing()}
    assert states["glob"] == ("off", "config changed") and states["proj"][0] == "running"
    assert env.warnings[0].endswith("; LSP servers stopped")
    await hub.close()
    await assert_all_gone(proj_pid)




def _format_hub(env: Env) -> FormatHub:
    specs = tuple(FormatterSpec(name, ("/bin/true", "{file}"), frozenset({".py"}), {}, source) for name, source in (("proj", "project"), ("glob", "global")))
    return FormatHub(FormatSetup(True, specs, (), ()), env.workspace, Guardrails.off(env.workspace), timeout=5)


