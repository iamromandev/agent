"""What the plugin asks the user to trust, the PATH-independent keys, and how the servers follow that trust."""

from __future__ import annotations

import os
from pathlib import Path

import pytest
from helpers import FakeHost, Switch, loaded, make_ctx, pgids, put, servers, started
from sdk.plugins import PluginContext, TrustItems
from sdk.testing.helpers import assert_all_gone
from sdk.testing.tools import make_guard

from lsp_plugin.config.lines import lsp_key, lsp_line
from lsp_plugin.config.table import ServerSpec
from lsp_plugin.main import LspPlugin
from lsp_plugin.testing import fake_lsp

HEADER = ".agent/settings.json in this folder wants to start these language servers on your machine:"
FOOTER = "Language servers run in this folder like bash; their messages are added to write and edit results."


def test_the_line_is_the_command_as_a_shell_sees_it_with_odd_characters_written_out() -> None:
    spec = ServerSpec("my\x1bls", "/opt/bin/ls p", ("--stdio", "a" + " " * 5 + "b"), frozenset({".m"}), {"K": "v"}, "project")
    assert lsp_line(spec) == "lsp my\\x1bls: '/opt/bin/ls p' --stdio 'a␠×5b'  (env: K)"  # noqa: RUF001


def test_off_asks_for_nothing(workspace: Path) -> None:
    assert LspPlugin().trust_needs(None, None, workspace) is None
    assert LspPlugin().trust_needs({"lsp": False}, None, workspace) is None


def test_a_project_server_is_listed_with_header_footer_and_configured_key(tmp_path: Path, workspace: Path) -> None:
    program = fake_lsp(tmp_path, "fake")
    needs = LspPlugin().trust_needs(None, servers(program), workspace)
    assert needs is not None and needs.global_items is None and needs.evidence == b""
    assert needs.project == TrustItems(
        (f"lsp fake: {program}",), ("language server", "language servers"), "language servers", HEADER, FOOTER, (f"lsp fake: {program}",)
    )


def test_a_global_server_is_listed_for_the_global_prompt_only(tmp_path: Path, workspace: Path) -> None:
    needs = LspPlugin().trust_needs(servers(fake_lsp(tmp_path, "fake")), None, workspace)
    assert needs is not None and needs.project is None and needs.global_items is not None
    assert needs.global_items.lines[0].startswith("lsp fake: ")


def test_a_global_setting_with_only_global_servers_needs_no_project_trust(workspace: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    folder = tmp_path / "bin"
    folder.mkdir()
    fake_lsp(folder, "ty")
    monkeypatch.setenv("PATH", str(folder))
    needs = LspPlugin().trust_needs({"lsp": True}, None, workspace)
    assert needs is not None and needs.project is None and needs.global_items is not None


def _keys(tmp_path: Path, workspace: Path, path_folder: str, monkeypatch: pytest.MonkeyPatch) -> tuple[tuple[str, ...], tuple[str, ...]]:
    folder = tmp_path / path_folder
    folder.mkdir()
    fake_lsp(folder, "ty")
    monkeypatch.setenv("PATH", str(folder))
    needs = LspPlugin().trust_needs(None, {"lsp": True}, workspace)
    assert needs is not None and needs.project is not None and needs.project.keys is not None
    return needs.project.lines, needs.project.keys


def test_the_trust_key_does_not_depend_on_path(tmp_path: Path, workspace: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # Bug caught: the hash held the PATH-resolved program, so a daemon or shell with another PATH asked again.
    lines_a, keys_a = _keys(tmp_path, workspace, "one", monkeypatch)
    lines_b, keys_b = _keys(tmp_path, workspace, "two", monkeypatch)
    assert keys_a == keys_b == ("lsp ty: ty server",)
    assert lines_a != lines_b  # the prompt still shows the program it found


def test_a_workspace_venv_program_is_keyed_by_its_venv_path(workspace: Path) -> None:
    spec = ServerSpec("ty", str(workspace / ".venv/bin/ty"), ("server",), frozenset({".py"}), {}, "project", ident=".venv/bin/ty")
    assert lsp_key(spec) == "lsp ty: .venv/bin/ty server"


async def test_an_untrusted_project_server_never_starts_until_trust_is_given_and_stops_after_a_withdrawal(
    tmp_path: Path, workspace: Path, dump: Path
) -> None:
    trusted = Switch(False)
    plugin = loaded(tmp_path, workspace, where="project", project=trusted)
    assert await plugin.after_write(put(workspace), 10_000) is None and started(dump) == []
    trusted.on = True
    result = await plugin.after_write(put(workspace), 10_000)
    assert result is not None and result.block and len(started(dump)) == 1
    assert plugin.trust_withdraw("global") is None  # nothing global to stop
    [pgid] = pgids(dump)
    assert plugin.trust_withdraw("project") == "LSP servers stopped"
    await assert_all_gone(pgid)
    assert await plugin.after_write(put(workspace), 10_000) is None
    host = FakeHost()
    await plugin.commands()[0].run("", host)
    assert host.notices[0][1] == "fake (project) off: config changed"
    await plugin.close()


@pytest.mark.parametrize("withdrawn", ["global", "project"])
async def test_a_withdrawal_kills_only_that_sources_server(tmp_path: Path, workspace: Path, dump: Path, withdrawn: str) -> None:
    # Bug caught: withdrawing one source stops every server, or none (a config change must not leave its process running).
    folder = tmp_path / "bin"
    folder.mkdir()
    g = {"servers": {"g": {"command": str(fake_lsp(folder, "g")), "extensions": [".py"]}}}
    p = {"servers": {"p": {"command": str(fake_lsp(folder, "p")), "extensions": [".js"]}}}
    plugin = LspPlugin()
    plugin.trust_needs({"lsp": g}, {"lsp": p}, workspace)
    plugin.tools(make_ctx(workspace))
    assert await plugin.after_write(put(workspace, "a.py"), 10_000) is not None
    [g_pgid] = pgids(dump)
    assert await plugin.after_write(put(workspace, "a.js"), 10_000) is not None
    [p_pgid] = pgids(dump) - {g_pgid}
    gone, kept = (g_pgid, p_pgid) if withdrawn == "global" else (p_pgid, g_pgid)
    assert plugin.trust_withdraw(withdrawn) == "LSP servers stopped"
    await assert_all_gone(gone)
    os.killpg(kept, 0)  # still alive
    await plugin.close()
    await assert_all_gone(kept)


async def test_a_global_server_is_held_while_the_global_config_is_not_active(tmp_path: Path, workspace: Path) -> None:
    active = Switch(False)
    plugin = loaded(tmp_path, workspace, where="global", global_active=active)
    assert await plugin.after_write(put(workspace), 10_000) is None
    active.on = True
    assert await plugin.after_write(put(workspace), 10_000) is not None
    assert plugin.trust_withdraw("project") is None
    assert plugin.trust_withdraw("global") == "LSP servers stopped"
    await plugin.close()


async def test_a_bare_context_fails_closed(tmp_path: Path, workspace: Path, dump: Path) -> None:
    plugin = LspPlugin()
    plugin.trust_needs(servers(fake_lsp(tmp_path, "fake")), None, workspace)
    plugin.tools(PluginContext(None, make_guard(workspace), workspace))
    assert await plugin.after_write(put(workspace), 10_000) is None and started(dump) == []
