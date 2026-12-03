"""The daemon's HTTP API over a real Unix socket, driven with httpx against a daemon over a scripted provider."""

from __future__ import annotations

import json
import os
from pathlib import Path

from core.engine.configguard import GlobalMarker, marker_path
from core.engine.lsp.config import BUILTINS
from core.engine.provider.base import Done, TextDelta

REPLY = [TextDelta("ok"), Done(1, 1)]
SECRET = "ghp_" + "a1B2c3D4e5F6g7H8i9J0k1L2m3N4o5P6q7R8"  # the shape of a GitHub token: redacted everywhere


async def test_hello_needs_no_client_and_every_response_names_the_protocol(serve) -> None:
    served = await serve()
    anon = served.client("A")
    del anon.headers["X-Agent-Client"]
    hello = await anon.get("/v1/hello")
    assert hello.status_code == 200 and hello.headers["x-agent-protocol"] == "1"
    assert hello.json()["v"] == 1 and hello.json()["workspace"] == str(served.workspace)
    missing = await anon.get("/v1/sessions")
    assert missing.status_code == 400 and missing.headers["x-agent-protocol"] == "1"












def _secret_hook(ws: Path) -> None:
    (ws / ".agent").mkdir()
    settings = {"hooks": {"PreToolUse": [{"command": f"echo {SECRET}"}]}, "permissions": {"allow": [f"bash(echo {SECRET})"]}}
    (ws / ".agent" / "settings.json").write_text(json.dumps(settings))


















def _project_server(ws: Path) -> None:
    (ws / ".agent").mkdir()
    (ws / ".agent" / "mcp.json").write_text(json.dumps({"servers": {"tools": {"command": "true"}}}))




MINE = {"command": "/bin/sh", "args": ["-c", "x"], "extensions": [".m"], "env": {"NODE_OPTIONS": "-r y"}}
# the built-ins are switched off: which of them is on PATH is not this test's business
LSP_SERVER = {"lsp": {"servers": {**{b.name: False for b in BUILTINS}, "mine": MINE}}}


def _project_lsp(ws: Path) -> None:
    (ws / ".agent").mkdir()
    (ws / ".agent" / "settings.json").write_text(json.dumps(LSP_SERVER))


def _held_global_lsp(ws: Path) -> None:
    folder = Path(os.environ["XDG_CONFIG_HOME"]) / "agent"
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "settings.json").write_text(json.dumps(LSP_SERVER))
    GlobalMarker(marker_path()).write(["~/.config/agent/settings.json"])




async def test_the_daemons_global_trust_ask_lists_the_held_global_lsp_server(serve) -> None:
    served = await serve(setup=_held_global_lsp)
    asks = (await served.open(served.client("A")))["snapshot"]["asks"]
    (ask,) = [a for a in asks if a["kind"] == "global_trust"]
    assert "lsp mine: /bin/sh -c x  (env: NODE_OPTIONS)" in ask["request"]["lines"]


























