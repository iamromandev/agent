"""A fake OpenAI-compatible server for tests: Starlette-free ASGI under uvicorn on 127.0.0.1:0, in its own thread.

It runs in a thread with its own event loop, so it serves sync tests (`build_runtime` runs its own loop) and async
ones alike. `/v1/chat/completions` answers with the next `Reply` of `chat` (an SSE fixture from `fixtures/openai/`,
an HTTP status, a stream that drops or hangs); `/v1/models` with `models` (None: 404). Every request is recorded
with its lower-cased headers and JSON body. Its port is registered with the no-network guard for its lifetime.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import threading
from collections.abc import Generator
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import uvicorn
from starlette.types import Receive, Scope, Send

from engine.testing.plugin import LOCAL_TEST_PORTS

FIXTURES = Path(__file__).parent / "openai"


@dataclass
class Reply:
    status: int = 200
    body: bytes = b""
    headers: tuple[tuple[str, str], ...] = (("content-type", "text/event-stream"),)
    drop: bool = False  # send the body, then break the connection without ending the response
    hang: bool = False  # send the body, then never finish


def sse(name: str, **kwargs: Any) -> Reply:
    """The SSE fixture `fixtures/openai/<name>.sse`; a stream that drops or hangs never gets to its `[DONE]`."""
    body = (FIXTURES / f"{name}.sse").read_bytes()
    if kwargs.get("drop") or kwargs.get("hang"):
        body = body.replace(b"data: [DONE]\n", b"")
    return Reply(body=body, **kwargs)


def status(code: int, body: object = b"", headers: tuple[tuple[str, str], ...] = ()) -> Reply:
    raw = body if isinstance(body, bytes) else json.dumps(body).encode()
    return Reply(code, raw, (("content-type", "application/json"), *headers))


@dataclass
class Request:
    method: str
    path: str
    headers: dict[str, str]
    body: Any  # parsed JSON, or None


@dataclass
class FakeOpenAI:
    chat: list[Reply] = field(default_factory=list)
    models: Any = field(default_factory=lambda: {"data": [{"id": "m1", "object": "model"}]})  # None: 404
    models_hang: bool = False
    replies: dict[str, Reply] = field(default_factory=dict)  # by path, before the answers above (every request)
    port: int = 0
    requests: list[Request] = field(default_factory=list)
    disconnected: threading.Event = field(default_factory=threading.Event)  # a hanging stream saw its client go

    @property
    def url(self) -> str:
        return f"http://127.0.0.1:{self.port}/v1"

    def paths(self) -> list[str]:
        return [r.path for r in self.requests]

    def chats(self) -> list[Any]:
        return [r.body for r in self.requests if r.path == "/v1/chat/completions"]

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] == "lifespan":
            while (message := await receive())["type"] != "lifespan.shutdown":
                if message["type"] == "lifespan.startup":
                    await send({"type": "lifespan.startup.complete"})
            await send({"type": "lifespan.shutdown.complete"})
            return
        raw = b""
        while True:
            message = await receive()
            raw += message.get("body", b"")
            if not message.get("more_body"):
                break
        try:
            body = json.loads(raw) if raw else None
        except ValueError:
            body = None
        path = scope["path"]
        self.requests.append(Request(scope["method"], path, {k.decode().lower(): v.decode() for k, v in scope["headers"]}, body))
        if path in self.replies:
            reply = self.replies[path]
        elif path == "/v1/models":
            if self.models_hang:
                await asyncio.sleep(3600)
            reply = status(404, {"error": {"message": "no such route"}}) if self.models is None else status(200, self.models)
        elif path == "/v1/chat/completions":
            reply = self.chat.pop(0) if self.chat else status(500, {"error": {"message": "script exhausted"}})
        else:
            reply = status(404)
        await send(
            {"type": "http.response.start", "status": reply.status, "headers": [(k.encode(), v.encode()) for k, v in reply.headers]}
        )
        await send({"type": "http.response.body", "body": reply.body, "more_body": reply.drop or reply.hang})
        if reply.drop:
            raise RuntimeError("dropped on purpose")  # uvicorn closes the connection mid-response
        if reply.hang:
            while (await receive())["type"] != "http.disconnect":
                pass
            self.disconnected.set()


@contextlib.contextmanager
def serve_openai(**kwargs: Any) -> Generator[FakeOpenAI]:
    fake = FakeOpenAI(**kwargs)
    server = uvicorn.Server(uvicorn.Config(fake, host="127.0.0.1", port=0, log_level="critical", lifespan="on"))
    thread = threading.Thread(target=lambda: asyncio.run(server.serve()), daemon=True)
    thread.start()
    try:
        for _ in range(400):
            if server.started and server.servers and server.servers[0].sockets:
                break
            threading.Event().wait(0.0125)
        else:
            raise RuntimeError("fake OpenAI server did not start")
        fake.port = server.servers[0].sockets[0].getsockname()[1]
        LOCAL_TEST_PORTS.add(fake.port)
        yield fake
    finally:
        LOCAL_TEST_PORTS.discard(fake.port)
        server.should_exit = True
        server.force_exit = True
        thread.join(5)


@contextlib.contextmanager
def refused_url() -> Generator[str]:
    """A loopback URL nothing listens on (a port that was just free), let through the no-network guard while the
    block runs, so the refusal is the OS's, not the guard's."""
    import socket

    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    LOCAL_TEST_PORTS.add(port)
    try:
        yield f"http://127.0.0.1:{port}/v1"
    finally:
        LOCAL_TEST_PORTS.discard(port)
