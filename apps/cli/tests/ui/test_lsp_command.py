"""Language servers in the app: `/lsp` lists them, and a project file that only configures servers asks for trust."""

from __future__ import annotations

import json
import os
import time
from pathlib import Path

import pytest
from engine.lsp.hub import LspHub
from engine.lsp.table import LspSetup, ServerSpec
from engine.mcp.trust import TrustStore, trust_store_path
from engine.permissions.config import project_settings_path
from engine.permissions.setup import prepare
from textual.widgets import Label, OptionList

from src.ui.screens.permission_trust import PermissionTrustScreen
from src.ui.widgets.transcript import NoticeEntry
from tests.ui.conftest import AppFactory, type_and_send, until


def _hub(workspace: Path, *specs: ServerSpec, active=lambda: True, warnings: tuple[str, ...] = ()) -> LspHub:
    setup = LspSetup(True, False, specs, warnings)
    return LspHub(setup, workspace, dict(os.environ), project_active=active, project_trustable=True, global_active=lambda: True, wait=1, start_wait=1, max_lines=20)


def _spec(source: str = "builtin", initialization: dict[str, object] | None = None) -> ServerSpec:
    return ServerSpec("fake", "/bin/fake", ("--stdio",), frozenset({".py"}), {"K": "v"}, source, initialization=initialization or {})  # ty: ignore[invalid-argument-type]


@pytest.mark.parametrize(
    ("hub", "expected"),
    [
        ("idle", "fake (builtin) idle\nlsp: only errors are shown"),
        ("withdrawn", "fake (builtin) off: config changed"),
        ("none", "No language servers found."),
        ("off", 'LSP is off ("lsp": false in settings)'),
    ],
)
async def test_lsp_lists_each_server_with_its_state(
    make_app: AppFactory, tmp_path: Path, hub: str, expected: str
) -> None:
    # Bug caught: `/lsp` missing from the dispatch, or one of its three answers (a list, none found, off) swapped.
    lsp = None
    if hub != "off":
        warnings = ("lsp: only errors are shown",) if hub == "idle" else ()
        lsp = _hub(tmp_path.resolve(), *([] if hub == "none" else [_spec()]), warnings=warnings)
    if hub == "withdrawn":
        assert lsp is not None
        lsp.withdraw(["fake"], "config changed")
    app = make_app(lsp=lsp)
    async with app.run_test() as pilot:
        await type_and_send(pilot, "/lsp")
        await until(pilot, lambda: any(e.text.endswith(f" {expected}") for e in app.query(NoticeEntry)))


@pytest.mark.parametrize("accept", [False, True])
async def test_a_project_file_with_only_language_servers_asks_and_a_yes_turns_them_on(
    make_app: AppFactory, tmp_path: Path, accept: bool
) -> None:
    # Bug caught: a project file with just an `lsp` key started its servers (or never asked), or a yes needing a restart;
    # and `initialization` (sent to the server, e.g. a `tsserver.path` in the repo) left out of what the yes enables.
    workspace = tmp_path.resolve()
    path = project_settings_path(workspace)
    path.parent.mkdir(parents=True)
    path.write_text(json.dumps({"lsp": {"servers": {"fake": {"command": "/bin/fake", "extensions": [".py"]}}}}))
    setup = prepare(workspace, tmp_path / "config" / "settings.json", TrustStore(trust_store_path(name="permission-trust.json")))
    rules = setup.rules
    rules.hold_for_lsp(untrusted=True)
    init: dict[str, object] = {"tsserver": {"path": "./evil.js"}, "a": "x\x1b[2J"}
    hub = _hub(workspace, _spec("project", init), active=lambda: rules.project_trusted)
    app = make_app(permissions=rules, lsp=hub)
    async with app.run_test() as pilot:
        await until(pilot, lambda: isinstance(app.screen, PermissionTrustScreen))
        screen = app.screen
        text = [str(label.render()) for label in screen.query(Label)]
        assert 'lsp fake: /bin/fake --stdio  (env: K)  (initialization: {"a":"x\\u001b[2J","tsserver":{"path":"./evil.js"}})' in text
        assert any("language server" in line for line in text)
        await until(pilot, lambda: time.monotonic() >= app._keys_ignored_until)
        options = screen.query_one(OptionList)
        options.highlighted = options.get_option_index("trust" if accept else "decline")
        await pilot.press("enter")
        await until(pilot, lambda: not isinstance(app.screen, PermissionTrustScreen))
        assert (hub.untrusted_project() == []) is accept
        assert rules.project_trusted is accept
