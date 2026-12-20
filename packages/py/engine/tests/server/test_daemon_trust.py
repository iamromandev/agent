"""The daemon's launch trust prompts: asked once, in today's order (global, then MCP, then permissions)."""

from __future__ import annotations

import json
import os
from pathlib import Path

from sdk.testing.helpers import wait_until

from engine.mcp.trust import TrustStore, trust_store_path

PROJECT = {"permissions": {"allow": ["bash(ls)"]}, "hooks": {"Stop": [{"command": "true"}]}}


def _project(ws: Path) -> bytes:
    (ws / ".agent").mkdir(parents=True, exist_ok=True)
    raw = json.dumps(PROJECT).encode()
    (ws / ".agent" / "settings.json").write_bytes(raw)
    return raw


async def _next_ask(served, kind: str):
    await wait_until(lambda: any(a.kind == kind for a in served.daemon.pending_asks()))
    return next(a for a in served.daemon.pending_asks() if a.kind == kind)


async def _answer(served, ask) -> None:
    got = await served.client("A").post(f"/v1/asks/{ask.ask_id}", json={"trust": True})
    assert got.status_code == 200, got.text


async def test_an_untrusted_project_settings_file_is_asked_and_trust_activates_its_rules(serve) -> None:
    # Bug caught: the daemon skipping the prompt, or answering yes without writing the trust store.
    raw = b""

    def setup(ws: Path) -> None:
        nonlocal raw
        raw = _project(ws)

    served = await serve(setup=setup)
    store = TrustStore(trust_store_path(name="permission-trust.json"))
    assert not store.is_trusted(served.workspace, raw)
    ask = await _next_ask(served, "permission_trust")
    assert "allow bash(ls)" in ask.request.lines[0]
    assert any(line.startswith("hook Stop") for line in ask.request.lines)
    assert not served.daemon.rt.permissions.rules.project_trusted

    await _answer(served, ask)
    await wait_until(lambda: store.is_trusted(served.workspace, raw))
    assert served.daemon.rt.permissions.rules.project_trusted


async def test_the_global_marker_asks_the_global_prompt_before_the_project_one(serve) -> None:
    # Bug caught: the prompts swapping order, or the marker not holding the global rules until trusted.
    def setup(ws: Path) -> None:
        _project(ws)
        config = Path(os.environ["XDG_CONFIG_HOME"]) / "agent"
        config.mkdir(parents=True, exist_ok=True)
        (config / "settings.json").write_text(json.dumps({"permissions": {"allow": ["bash(pwd)"]}}))
        data = trust_store_path(name="config-changed.json").parent
        data.mkdir(parents=True, exist_ok=True)
        (data / "config-changed.json").write_text(json.dumps({"marker": 1, "at": "2026-01-01T00:00:00+00:00", "files": []}))

    served = await serve(setup=setup)
    ask = await _next_ask(served, "global_trust")
    assert any("bash(pwd)" in line for line in ask.request.lines)
    assert [a.kind for a in served.daemon.pending_asks()] == ["global_trust"]  # the project's waits its turn

    await _answer(served, ask)
    await _next_ask(served, "permission_trust")
    assert not trust_store_path(name="config-changed.json").exists()


async def test_a_project_file_with_only_instruction_urls_is_asked_with_the_url_listed(serve) -> None:
    # Bug caught: the daemon skipping the prompt for a file with just an `instructions` key, so a trusted-by-nobody URL
    # is fetched for a shared session (or never, because the project is held untrusted and nothing can accept it).
    def setup(ws: Path) -> None:
        (ws / ".agent").mkdir(parents=True, exist_ok=True)
        (ws / ".agent" / "settings.json").write_text(json.dumps({"instructions": ["https://x.test/rules.md"]}))

    served = await serve(setup=setup)
    ask = await _next_ask(served, "permission_trust")
    assert "instructions https://x.test/rules.md" in ask.request.lines
    rules = served.daemon.rt.permissions.rules
    assert not rules.project_trusted
    await _answer(served, ask)
    await wait_until(lambda: rules.project_trusted)
