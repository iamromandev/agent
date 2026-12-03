"""`RemotePort` without the app, against a daemon in the test: the reconnect paths (a dropped stream, a new daemon, an
unsaved session that is gone, an overflow, a reconnect that fails) and a daemon that answers with a wrong shape."""

from __future__ import annotations

import asyncio
import json
import os
import sys
from pathlib import Path
from typing import Any

import httpx
import pytest
import src.tui.remote as remote
from core.engine import Notice
from core.engine.provider.base import Done, TextDelta
from core.testing.daemon import data_home, serve
from core.testing.helpers import wait_until
from src.tui.remote import UNSAVED_LOST, DaemonGone, Reconnected, RemotePort

__all__ = ["data_home", "serve"]

REPLY = [TextDelta("ok"), Done(1, 1)]


class Seen:
    """What the port hands the app."""

    def __init__(self) -> None:
        self.events: list[object] = []
        self.asks: list[object] = []

    async def on_event(self, event: object) -> None:
        self.events.append(event)

    def notices(self) -> list[str]:
        return [e.text for e in self.events if isinstance(e, Notice)]

    def of(self, kind: type) -> list[Any]:
        return [e for e in self.events if isinstance(e, kind)]


@pytest.fixture(autouse=True)
def quick(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(remote, "RECONNECT_WAIT", 3.0)
    monkeypatch.setattr(remote, "RETRY_STEP", 0.05)


async def _port(served, seen: Seen, resume: str | None = None) -> RemotePort:
    port = RemotePort(served.socket, served.workspace, client_id="A")
    await port.connect()
    await port.open(resume)
    port.subscribe(seen.on_event, seen.asks.append)
    return port


async def _restart(serve, served):
    served.daemon.request_stop()
    await asyncio.wait_for(served.task, 10)
    return await serve([REPLY])




async def test_an_unsaved_session_the_daemon_lost_becomes_a_new_one_with_a_notice(serve) -> None:
    served = await serve()
    seen = Seen()
    port = await _port(served, seen)
    try:
        lost = port.session_id
        await _restart(serve, served)
        await wait_until(lambda: UNSAVED_LOST in seen.notices(), 8)
        assert port.session_id != lost and any(r.snapshot is not None for r in seen.of(Reconnected))
    finally:
        await port.close()






async def test_a_reconnect_that_fails_ends_in_daemon_gone_with_its_reason_and_keep_waiting_tries_again(
    serve, monkeypatch
) -> None:
    served = await serve()
    seen = Seen()
    port = await _port(served, seen)
    try:
        tries = 0

        async def broken() -> bool:
            nonlocal tries
            tries += 1
            raise KeyError("pid")

        monkeypatch.setattr(port, "_come_back", broken)
        host = served.daemon.host(port.session_id)
        await wait_until(lambda: bool(host.bus.subscribers))
        for sub in list(host.bus.subscribers):
            host.bus.unsubscribe(sub)
        await wait_until(lambda: bool(seen.of(DaemonGone)))
        assert "reconnecting to the agent daemon failed" in seen.of(DaemonGone)[0].reason
        assert port._reader is not None and not port._reader.done()  # never dies silently
        port.keep_waiting()  # the daemon is fine: the stream comes back
        await wait_until(lambda: Reconnected(None) in seen.events)
        assert tries == 1
    finally:
        await port.close()


def _answering(body: bytes) -> httpx.AsyncClient:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, content=body, headers={"content-type": "application/json"})

    return httpx.AsyncClient(transport=httpx.MockTransport(handler), base_url="http://agent")






async def test_model_length_comes_from_the_daemon_and_a_failure_is_a_catalog_error(serve) -> None:
    served = await serve([REPLY])
    catalog = served.daemon.rt.catalog
    catalog.lengths["other:7b"] = 32768
    catalog.fail_length.add("fake")
    port = await _port(served, Seen())
    try:
        assert await port.model_length("other:7b") == 32768
        assert await port.model_length("missing") is None  # unknown length, not an error
        with pytest.raises(remote.CatalogError, match="Could not read fake"):
            await port.model_length("fake")
    finally:
        await port.close()


def _logging_hook(log: Path):
    code = f"import sys, json; open({str(log)!r}, 'a').write(json.load(sys.stdin)['source'] + '\\n')"

    def setup(ws: Path) -> None:
        folder = Path(os.environ["XDG_CONFIG_HOME"]) / "agent"
        folder.mkdir(parents=True, exist_ok=True)
        command = f'{sys.executable} -c "{code}"'
        (folder / "settings.json").write_text(json.dumps({"hooks": {"SessionStart": [{"command": command}]}}))

    return setup




