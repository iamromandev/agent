"""The real runtime with a remote MCP server in the global mcp.json: stored logins connect it, without them it
needs a login, and no browser opens either way (AC12: headless and the daemon build the same runtime)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from core.engine.commands.builtins import BUILTINS
from core.engine.mcp.oauth import OAuthStore
from core.info import mcp_summary
from core.runtime import build_runtime
from core.testing.daemon import data_home
from core.testing.fakes import FakeCatalog, ScriptedProvider
from mcp.shared.auth import OAuthClientInformationFull, OAuthToken

from tests.fixtures.http_mcp import OAuthState, oauth_intercept, serve_mcp

__all__ = ["data_home"]


async def _runtime(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, url: str, store_tokens: bool, data_home: Path):
    config = tmp_path / "config"
    monkeypatch.setenv("XDG_CONFIG_HOME", str(config))
    (config / "agent").mkdir(parents=True)
    (config / "agent" / "mcp.json").write_text(json.dumps({"servers": {"r": {"url": url}}}))
    ws = tmp_path / "ws"
    ws.mkdir()
    if store_tokens:
        storage = OAuthStore(data_home / "agent" / "mcp-oauth.json", ws).for_url(url)
        await storage.set_tokens(OAuthToken(access_token="AT-NEW", token_type="Bearer", expires_in=3600))
        await storage.set_client_info(OAuthClientInformationFull(client_id="c", redirect_uris=["http://127.0.0.1:1/cb"]))
    return build_runtime(
        ws, BUILTINS, terminals=False, provider=ScriptedProvider([]), catalog=FakeCatalog(["fake"]), checkpoints=False
    )


async def test_a_stored_login_connects_the_server(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, data_home: Path) -> None:
    async with serve_mcp(intercept=oauth_intercept(OAuthState())) as remote:
        rt = await _runtime(tmp_path, monkeypatch, remote.url, True, data_home)
        try:
            rt.mcp.start()
            await rt.mcp.wait_started()
            assert [s.status for s in rt.mcp.states()] == ["ready"]
            assert "r (global) ready http " in mcp_summary(rt.mcp)
            assert "AT-NEW" not in mcp_summary(rt.mcp) + repr(rt.mcp.states())
        finally:
            await rt.close()


async def test_without_a_login_the_server_shows_needs_login(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, data_home: Path
) -> None:
    async with serve_mcp(intercept=oauth_intercept(OAuthState())) as remote:
        rt = await _runtime(tmp_path, monkeypatch, remote.url, False, data_home)
        try:
            rt.mcp.start()
            await rt.mcp.wait_started()
            assert mcp_summary(rt.mcp).startswith("r (global) needs login http ")
        finally:
            await rt.close()
