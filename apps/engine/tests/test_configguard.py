"""`ConfigGuard.react`: what the agent does when the config watch reports a change (rules, stores, MCP, marker)."""

from __future__ import annotations

import asyncio
import json
import os
import threading
from collections.abc import Mapping, Sequence
from pathlib import Path

import pytest
from sdk.testing.helpers import assert_all_gone
from src.configguard import ConfigGuard, GlobalMarker
from src.configwatch import Cause, ConfigWatch, WatchedSet
from src.lsp.config import LspSetup, ServerSpec
from src.lsp.hub import LspHub
from src.mcp.trust import TrustStore
from src.permissions.config import project_settings_path
from src.permissions.setup import Rules, prepare
from src.plugins import Plugins
from src.testing.lsp_fakes import fake_lsp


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

    def guard(self, rules: Rules, lsp: LspHub | None = None, plugins: Plugins | None = None) -> ConfigGuard:
        guard = ConfigGuard(
            self.workspace,
            rules,
            self.mcp,
            [self.perm_store, self.mcp_store],
            self.marker,
            home=self.tmp / "home",
            lsp=lsp,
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


def _formatters_plugin(env: Env, *others: str) -> tuple[Plugins, dict[str, list[str]]]:
    """Stands in for the format plugin (its own tests pin its answers): it says `formatters stopped` when told, and any
    other plugins named in `others` say `<name> stopped`; each records what it was asked."""
    from tests.test_plugin_trust import Trusty
    from tests.test_plugins import ep, load

    plugins = [Trusty("format", withdraw="formatters stopped"), *(Trusty(name, withdraw=f"{name} stopped") for name in others)]
    return load(env.tmp, [ep(p.name, p) for p in plugins]), {p.name: p.withdrawn for p in plugins}


async def test_a_project_change_warning_names_the_stopped_lsp_servers_then_the_formatters(
    env: Env, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Golden: the whole text, in this order (the formatters now answer through the plugin withdraw hook)."""
    hub, _ = _hub(env, monkeypatch)
    plugins, asked = _formatters_plugin(env)
    guard = env.guard(env.rules(), lsp=hub, plugins=plugins)
    watch = env.watch(guard)

    project_settings_path(env.workspace).write_text("{}")
    watch.check(Cause.background())
    await guard.settle()

    assert env.warnings == [
        "config changed by a background process or terminal (during the turn): .agent/settings.json; "
        "project trust revoked — the next launch will ask; LSP servers stopped; formatters stopped"
    ]
    assert asked["format"] == ["project"]
    await hub.close()


def _withdrawing(env: Env, text: str | Exception | None) -> tuple[Plugins, list[str]]:
    from tests.test_plugin_trust import Trusty
    from tests.test_plugins import ep, load

    plugin = Trusty("p", withdraw=text)
    return load(env.tmp, [ep("p", plugin)]), plugin.withdrawn


async def test_a_change_to_both_sources_says_formatters_stopped_once(env: Env, monkeypatch: pytest.MonkeyPatch) -> None:
    # Bug caught: the plugin hook is asked per source, so its clause came twice ("; formatters stopped; formatters stopped").
    hub, _ = _hub(env, monkeypatch)
    plugins, asked = _formatters_plugin(env)
    guard = env.guard(env.rules(), lsp=hub, plugins=plugins)
    watch = env.watch(guard)

    project_settings_path(env.workspace).write_text("{}")
    (env.config / "settings.json").write_text("{}")
    watch.check(Cause.background())
    await guard.settle()

    assert asked["format"] == ["project", "global"]
    assert env.warnings[0].count("formatters stopped") == 1 and env.warnings[0].endswith("; formatters stopped")
    await hub.close()


async def test_a_plugins_withdraw_text_follows_the_formatters_text(env: Env, monkeypatch: pytest.MonkeyPatch) -> None:
    hub, _ = _hub(env, monkeypatch)
    plugins, asked = _formatters_plugin(env, "p")
    guard = env.guard(env.rules(), lsp=hub, plugins=plugins)
    watch = env.watch(guard)

    project_settings_path(env.workspace).write_text("{}")
    watch.check(Cause.background())
    await guard.settle()

    assert env.warnings == [
        "config changed by a background process or terminal (during the turn): .agent/settings.json; "
        "project trust revoked — the next launch will ask; LSP servers stopped; formatters stopped; p stopped"
    ]
    assert asked == {"format": ["project"], "p": ["project"]}
    await hub.close()


async def test_a_global_settings_change_asks_for_global_but_a_global_mcp_change_does_not(env: Env) -> None:
    plugins, asked = _withdrawing(env, "p stopped")
    guard = env.guard(env.rules(), plugins=plugins)
    watch = env.watch(guard)

    (env.config / "mcp.json").write_text("{}")
    watch.check(Cause.background())
    assert asked == [] and not env.warnings[-1].endswith("p stopped")

    (env.config / "settings.json").write_text("{}")
    watch.check(Cause.background())
    assert asked == ["global"] and env.warnings[-1].endswith("; p stopped")


async def test_a_plugin_that_fails_to_withdraw_is_a_problem_in_the_parentheses(env: Env) -> None:
    plugins, _ = _withdrawing(env, RuntimeError("x"))
    guard = env.guard(env.rules(), plugins=plugins)
    watch = env.watch(guard)

    project_settings_path(env.workspace).write_text("{}")
    watch.check(Cause.background())

    assert env.warnings[0].endswith("the next launch will ask (could not stop plugin p (RuntimeError))")


# --- plugin folders ----------------------------------------------------------------------------------------------


def _plugin(env: Env, **kwargs: object) -> tuple[Plugins, Path]:
    from tests.test_plugin_hooks import Hooked
    from tests.test_plugins import ep, load

    folder = env.tmp / "plug"
    folder.mkdir()
    plugin = Hooked("p", folders=[folder], **kwargs)  # ty: ignore[invalid-argument-type]
    return load(env.tmp, [ep("p", plugin)]), folder


async def test_a_change_in_only_a_plugin_folder_warns_with_the_plugins_text_and_touches_nothing_else(env: Env) -> None:
    from sdk.plugins import WatchReply

    plugins, folder = _plugin(env, reply=WatchReply("p says: changed", "p clause"))
    rules = env.rules()
    env.marker.write(["old"])
    guard = env.guard(rules, plugins=plugins)
    watch = env.watch(guard)
    watch.add_roots("p", [folder])
    before = (env.data / "config-changed.json").read_text()

    (folder / "n.md").write_text("x")
    watch.check(Cause.background())
    await guard.settle()

    assert env.warnings == ["p says: changed"]
    assert _allowed(rules) and not rules.revoked  # no trust revoked
    assert (env.data / "config-changed.json").read_text() == before  # no marker write
    assert env.stopped == [] and env.mcp.withdrawn == []


async def test_plugin_clause_joins_the_engine_warning_when_the_project_changed_too(env: Env) -> None:
    from sdk.plugins import WatchReply

    plugins, folder = _plugin(env, reply=WatchReply("alone", "p clause"))
    rules = env.rules()
    guard = env.guard(rules, plugins=plugins)
    watch = env.watch(guard)
    watch.add_roots("p", [folder])

    (folder / "n.md").write_text("x")
    project_settings_path(env.workspace).write_text("{}")
    watch.check(Cause.background())
    await guard.settle()

    assert len(env.warnings) == 1
    assert env.warnings[0].startswith("config changed by ") and "p clause" in env.warnings[0] and "alone" not in env.warnings[0]
    assert not _allowed(rules)  # the project change still revoked trust


async def test_a_raising_watch_changed_gives_a_failure_warning(env: Env) -> None:
    plugins, folder = _plugin(env, fail={"watch_changed": RuntimeError("x")})
    guard = env.guard(env.rules(), plugins=plugins)
    watch = env.watch(guard)
    watch.add_roots("p", [folder])

    (folder / "n.md").write_text("x")
    watch.check(Cause.background())

    assert len(env.warnings) == 1 and "plugin p failed: RuntimeError" in env.warnings[0]


async def test_a_silent_plugin_says_nothing(env: Env) -> None:
    plugins, folder = _plugin(env, reply=None)
    guard = env.guard(env.rules(), plugins=plugins)
    watch = env.watch(guard)
    watch.add_roots("p", [folder])

    (folder / "n.md").write_text("x")
    watch.check(Cause.background())

    assert env.warnings == [] and guard.changes == []


async def test_a_bad_plugin_reply_keeps_the_engine_reaction_text(env: Env) -> None:
    plugins, folder = _plugin(env, reply=3)
    rules = env.rules()
    guard = env.guard(rules, plugins=plugins)
    watch = env.watch(guard)
    watch.add_roots("p", [folder])

    (folder / "n.md").write_text("x")
    project_settings_path(env.workspace).write_text("{}")
    watch.check(Cause.background())

    [text] = env.warnings
    assert text.startswith("config changed by ") and "project trust revoked" in text and "plugin p failed: invalid reply" in text
