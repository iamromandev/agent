"""SessionStart hooks in the daemon: once per session the daemon loads, for every client of that session."""

from __future__ import annotations

import json
import os
import sys
from collections.abc import Callable
from pathlib import Path

from core.engine.provider.base import Done, TextDelta

REPLY = [TextDelta("ok"), Done(1, 1)]


def _global_hook(command: str) -> Callable[[Path], None]:
    def setup(ws: Path) -> None:
        folder = Path(os.environ["XDG_CONFIG_HOME"]) / "agent"
        folder.mkdir(parents=True, exist_ok=True)
        (folder / "settings.json").write_text(json.dumps({"hooks": {"SessionStart": [{"command": command, "timeout": 60}]}}))

    return setup


def _logging_hook(log: Path) -> str:
    code = f"import sys, json; d = json.load(sys.stdin); open({str(log)!r}, 'a').write(d['source'] + '\\n'); print(json.dumps({{'context': 'CTX'}}))"
    return f"{sys.executable} -c \"{code}\""


async def _open(served, client, source: str | None, resume: str | None = None) -> dict:
    got = await client.post("/v1/sessions", json={"resume": resume, "source": source})
    assert got.status_code == 200, got.text
    return got.json()






def _slow(pid_file: Path) -> Callable[[Path], None]:
    return _global_hook(f"echo $$ > {pid_file}; exec sleep 30")














async def test_a_command_send_during_a_hook_gets_the_busy_line_too(serve, tmp_path) -> None:
    def setup(ws: Path) -> None:
        _slow(tmp_path / "pid")(ws)
        folder = ws / ".agent" / "commands"
        folder.mkdir(parents=True)
        (folder / "review.md").write_text("Review $ARGUMENTS")

    served = await serve(setup=setup)
    a = served.client("A")
    session_id = (await _open(served, a, "startup"))["session_id"]
    got = await a.post(f"/v1/sessions/{session_id}/messages", json={"text": "/review x", "command": True})
    assert got.json() == {"status": "refused", "reason": "busy — a session is loading"}
    assert served.provider.requests == []
    await a.post(f"/v1/sessions/{session_id}/interrupt")


