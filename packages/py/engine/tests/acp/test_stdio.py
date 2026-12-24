"""The stdio boundary of `agent acp`, in real child processes: only protocol messages on stdout, and a quick, clean exit."""

from __future__ import annotations

import json
import os
import signal
import subprocess
import sys
import threading
import time
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

import pytest
from sdk.testing.helpers import assert_all_gone, wait_until

from engine.config import get_settings
from engine.session import sessions_root
from engine.testing.helpers import wait_for_pids

SERVER = Path(__file__).parents[1] / "fixtures" / "acp_server.py"

CLAIM = """
import os, subprocess
from engine.acp.stdio import claim_stdio
in_fd, out_fd = claim_stdio()
print("stray print", flush=True)
subprocess.run(["/bin/sh", "-c", "echo from-child; cat"])
os.write(out_fd, b"protocol:" + os.read(in_fd, 100))
"""


def test_after_the_claim_a_print_and_a_child_reach_only_stderr_and_cannot_read_the_protocol() -> None:
    # Bug caught: the protocol keeps using fds 0 and 1, so a print or a child's output breaks the stream, or a child
    # that reads stdin swallows the editor's messages.
    run = subprocess.run([sys.executable, "-c", CLAIM], input=b"hello", capture_output=True, timeout=20)
    assert run.stdout == b"protocol:hello", run.stderr.decode()
    assert run.stderr.split() == [b"stray", b"print", b"from-child"]


def test_a_stdin_that_is_no_pipe_is_said_and_ends_the_process() -> None:
    # Bug caught: `agent acp < /dev/null` hangs for ever on macOS, where that cannot be waited for.
    run = subprocess.run([sys.executable, str(SERVER), "[]"], stdin=subprocess.DEVNULL, capture_output=True, timeout=20)
    assert run.returncode == 1 and run.stdout == b""
    assert b"must be pipes" in run.stderr


class Editor:
    """The other end of a real `agent acp` process: raw lines, and "once" to every approval."""

    def __init__(self, commands: list[str], stderr: Path) -> None:
        self.stderr = stderr
        self.lines: list[bytes] = []
        with stderr.open("wb") as log:
            self.process = subprocess.Popen(
                [sys.executable, str(SERVER), json.dumps(commands)], stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=log
            )
        self.limit = threading.Timer(30, self.process.kill)  # a reply that never comes fails the test, not the run
        self.limit.start()

    def write(self, line: bytes) -> None:
        assert self.process.stdin is not None
        self.process.stdin.write(line + b"\n")
        self.process.stdin.flush()

    def send(self, message: dict[str, Any]) -> None:
        self.write(json.dumps({"jsonrpc": "2.0", **message}).encode())

    def read(self) -> dict[str, Any]:
        assert self.process.stdout is not None
        line = self.process.stdout.readline()
        assert line, self.stderr.read_text()
        self.lines.append(line)
        message = json.loads(line)
        assert message["jsonrpc"] == "2.0"
        if message.get("method") == "session/request_permission":
            self.send({"id": message["id"], "result": {"outcome": {"outcome": "selected", "optionId": "once"}}})
        return message

    def request(self, request_id: int, method: str, **params: Any) -> dict[str, Any]:
        self.send({"id": request_id, "method": method, "params": params})
        while (message := self.read()).get("id") != request_id or "method" in message:
            pass
        return message

    def open(self, folder: Path) -> str:
        folder.mkdir(exist_ok=True)
        self.request(1, "initialize", protocolVersion=1, clientCapabilities={})
        return self.request(2, "session/new", cwd=str(folder), mcpServers=[])["result"]["sessionId"]


@pytest.fixture
def editor(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[Callable[[list[str]], Editor]]:
    monkeypatch.setenv("SHELL", "/bin/sh")
    started: list[Editor] = []

    def start(commands: list[str]) -> Editor:
        started.append(Editor(commands, tmp_path / "stderr"))
        return started[-1]

    yield start
    for one in started:
        one.limit.cancel()
        one.process.kill()
        one.process.communicate()


def test_hooks_commands_prints_and_a_broken_message_leave_only_json_rpc_on_stdout(
    editor: Callable[[list[str]], Editor], tmp_path: Path
) -> None:
    # Bug caught: a hook, a command or a print writes into the stream, one reads the editor's messages, or a line that
    # is not JSON ends the process.
    config = Path(os.environ["XDG_CONFIG_HOME"]) / "agent"
    config.mkdir(parents=True)
    noisy = [{"command": "echo hook-noise; echo hook-noise >&2; cat"}]
    (config / "settings.json").write_text(json.dumps({"hooks": {"SessionStart": noisy, "PreToolUse": noisy, "Stop": noisy}}))
    e = editor(["echo command-noise; echo x >&2; cat"])
    e.write(b"not json")
    assert e.read()["error"]["code"] == -32700
    session_id = e.open(tmp_path / "ws")
    got = e.request(3, "session/prompt", sessionId=session_id, prompt=[{"type": "text", "text": "go"}])
    assert got["result"] == {"stopReason": "end_turn"}
    assert any(b"command-noise" in line for line in e.lines)  # as the call's output, inside a message
    out, _ = e.process.communicate(timeout=10)  # closes stdin
    assert e.process.returncode == 0
    assert out == b""
    assert "a stray print" in e.stderr.read_text()


@pytest.mark.parametrize("how", ["end-of-input", "sigterm", "stuck-thread"])
async def test_the_process_ends_within_5_s_with_no_child_and_no_lock_left(
    editor: Callable[[list[str]], Editor], tmp_path: Path, how: str
) -> None:
    # Bug caught: a running command outlives the editor, the lock file stays, or a thread that never ends keeps the
    # process alive.
    e = editor([f"echo $$ > {tmp_path}/pid; exec sleep 60"])
    session_id = e.open(tmp_path / "ws")
    e.send({"id": 3, "method": "session/prompt", "params": {"sessionId": session_id, "prompt": [{"type": "text", "text": "go"}]}})
    while e.read().get("method") != "session/request_permission":
        pass
    pids = await wait_for_pids(tmp_path / "pid")
    locks = sessions_root(get_settings().sessions_dir)
    assert len(list(locks.rglob("*.lock"))) == 1
    if how == "stuck-thread":
        (tmp_path / "stuck").mkdir()
        e.send({"id": 4, "method": "session/new", "params": {"cwd": str(tmp_path / "stuck"), "mcpServers": []}})
        await wait_until(lambda: e.stderr.read_text().count("a stray print") == 2)
    began = time.monotonic()
    if how == "sigterm":
        e.process.send_signal(signal.SIGTERM)
    else:
        assert e.process.stdin is not None
        e.process.stdin.close()
    assert e.process.wait(timeout=8) == 0
    assert time.monotonic() - began < 5
    await assert_all_gone(*pids)
    assert list(locks.rglob("*.lock")) == []
