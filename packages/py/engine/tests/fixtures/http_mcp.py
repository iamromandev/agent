"""A remote MCP server for tests: the SDK's `MCPServer` (streamable HTTP or SSE) under uvicorn on 127.0.0.1:0.

Everything stays on the loopback interface. `serve_mcp` yields a `Remote` with the URL, a request counter and the
headers every request carried. Modes: a header the requests must carry (else 401), a redirect to another host, a
server that never answers.
"""

from __future__ import annotations

import asyncio
import contextlib
from collections.abc import AsyncGenerator, Awaitable, Callable
from dataclasses import dataclass, field
from typing import Any, Literal

import uvicorn
from mcp.server.mcpserver import Context, MCPServer
from mcp.server.transport_security import TransportSecuritySettings
from starlette.types import ASGIApp, Receive, Scope, Send


@dataclass
class Remote:
    url: str
    port: int
    requests: int = 0
    headers: list[dict[str, str]] = field(default_factory=list)  # lower-cased names, one per request
    extra: dict[str, Any] = field(default_factory=dict)

    def received(self, name: str) -> list[str]:
        return [h[name.lower()] for h in self.headers if name.lower() in h]


def make_server() -> MCPServer:
    server = MCPServer("fake")

    @server.tool()
    def echo(text: str) -> str:
        """Return the text it is given."""
        return text

    @server.tool()
    async def sleepy(seconds: float) -> str:
        """Answer after a while."""
        await asyncio.sleep(seconds)
        return "awake"

    @server.tool()
    async def work(ctx: Context) -> str:
        """Report progress twice, then answer."""
        await ctx.report_progress(1, 2, "halfway")
        await ctx.report_progress(2, 2)
        return "finished"

    return server


Mode = Literal["normal", "redirect", "hang"]
Intercept = Callable[[Remote, Scope, Receive, Send], Awaitable[bool]]


@contextlib.asynccontextmanager
async def serve_mcp(
    transport: Literal["http", "sse"] = "http",
    *,
    mode: Mode = "normal",
    require_header: tuple[str, str] | None = None,
    intercept: Intercept | None = None,
) -> AsyncGenerator[Remote]:
    server = make_server()
    security = TransportSecuritySettings(enable_dns_rebinding_protection=False)
    inner: ASGIApp = (
        server.streamable_http_app(host="127.0.0.1", transport_security=security)
        if transport == "http"
        else server.sse_app(host="127.0.0.1", transport_security=security)
    )
    remote = Remote("", 0)

    async def app(scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await inner(scope, receive, send)
            return
        remote.requests += 1
        remote.headers.append({k.decode().lower(): v.decode() for k, v in scope["headers"]})
        if intercept is not None and await intercept(remote, scope, receive, send):
            return
        if mode == "hang":
            await asyncio.sleep(3600)
        if mode == "redirect":
            await send(
                {"type": "http.response.start", "status": 307, "headers": [(b"location", b"http://127.0.0.2:9/x")]}
            )
            await send({"type": "http.response.body", "body": b""})
            return
        if require_header is not None:
            name, value = require_header
            if remote.headers[-1].get(name.lower()) != value:
                await send({"type": "http.response.start", "status": 401, "headers": []})
                await send({"type": "http.response.body", "body": b"unauthorized"})
                return
        await inner(scope, receive, send)

    config = uvicorn.Config(app, host="127.0.0.1", port=0, log_level="error", lifespan="on")
    uv = uvicorn.Server(config)
    task = asyncio.create_task(uv.serve())
    try:
        for _ in range(200):
            if uv.started and uv.servers and uv.servers[0].sockets:
                break
            await asyncio.sleep(0.025)
        else:
            raise RuntimeError("test server did not start")
        remote.port = uv.servers[0].sockets[0].getsockname()[1]
        path = "/mcp" if transport == "http" else "/sse"
        remote.url = f"http://127.0.0.1:{remote.port}{path}"
        yield remote
    finally:
        uv.should_exit = True
        uv.force_exit = True
        with contextlib.suppress(asyncio.CancelledError, Exception):
            await asyncio.wait_for(task, 5)


@dataclass
class OAuthState:
    """A minimal local OAuth server beside the MCP one: metadata, registration, token and refresh. `valid` holds the
    access tokens the MCP endpoint accepts; `refresh_ok` is whether a refresh token is honoured."""

    valid: set[str] = field(default_factory=lambda: {"AT-NEW", "AT-REFRESHED"})
    refresh_ok: bool = True
    codes: list[str] = field(default_factory=list)  # authorization codes the token endpoint was given
    grants: list[str] = field(default_factory=list)  # grant_type of each token request
    registrations: int = 0
    token_endpoint: str | None = None  # override the advertised token endpoint


async def _body(receive: Receive) -> bytes:
    body = b""
    while True:
        message = await receive()
        body += message.get("body", b"")
        if not message.get("more_body"):
            return body


async def _json(send: Send, status: int, data: Any, headers: list[tuple[bytes, bytes]] | None = None) -> None:
    import json

    payload = json.dumps(data).encode()
    head = [(b"content-type", b"application/json"), (b"content-length", str(len(payload)).encode()), *(headers or [])]
    await send({"type": "http.response.start", "status": status, "headers": head})
    await send({"type": "http.response.body", "body": payload})


def oauth_intercept(state: OAuthState) -> Intercept:
    from urllib.parse import parse_qs

    async def intercept(remote: Remote, scope: Scope, receive: Receive, send: Send) -> bool:
        path: str = scope["path"]
        base = f"http://127.0.0.1:{remote.port}"
        if path.startswith("/.well-known/oauth-protected-resource"):
            await _json(send, 200, {"resource": remote.url, "authorization_servers": [base]})
        elif path.startswith(("/.well-known/oauth-authorization-server", "/.well-known/openid-configuration")):
            await _json(
                send,
                200,
                {
                    "issuer": base,
                    "authorization_endpoint": f"{base}/authorize",
                    "token_endpoint": state.token_endpoint or f"{base}/token",
                    "registration_endpoint": f"{base}/register",
                    "response_types_supported": ["code"],
                    "grant_types_supported": ["authorization_code", "refresh_token"],
                    "code_challenge_methods_supported": ["S256"],
                    "token_endpoint_auth_methods_supported": ["none"],
                },
            )
        elif path == "/register":
            import json

            state.registrations += 1
            info = json.loads(await _body(receive))
            await _json(send, 201, {**info, "client_id": f"client-{state.registrations}"})
        elif path == "/token":
            form = {k: v[0] for k, v in parse_qs((await _body(receive)).decode()).items()}
            state.grants.append(form.get("grant_type", ""))
            if form.get("grant_type") == "refresh_token":
                if not state.refresh_ok:
                    await _json(send, 400, {"error": "invalid_grant"})
                else:
                    await _json(
                        send,
                        200,
                        {"access_token": "AT-REFRESHED", "token_type": "Bearer", "refresh_token": "RT-2", "expires_in": 3600},
                    )
            else:
                state.codes.append(form.get("code", ""))
                await _json(
                    send,
                    200,
                    {"access_token": "AT-NEW", "token_type": "Bearer", "refresh_token": "RT-1", "expires_in": 3600},
                )
        else:
            auth = remote.headers[-1].get("authorization", "")
            if auth.removeprefix("Bearer ") in state.valid and auth.startswith("Bearer "):
                return False  # the MCP endpoint itself
            challenge = f'Bearer resource_metadata="{base}/.well-known/oauth-protected-resource"'
            await _json(send, 401, {"error": "unauthorized"}, [(b"www-authenticate", challenge.encode())])
        return True

    return intercept
