"""The language-server client against the fake server."""

from __future__ import annotations

import json
import os
from collections.abc import Iterator
from pathlib import Path

import pytest
from sdk.testing.helpers import assert_all_gone

from engine.lsp.server import LspServer
from engine.lsp.table import ServerSpec
from engine.testing.lsp import fake_lsp


class Maker:
    def __init__(self, tmp_path: Path, workspace: Path) -> None:
        self.tmp_path, self.workspace = tmp_path, workspace
        self.made: list[LspServer] = []

    def __call__(self, init: dict[str, object] | None = None) -> LspServer:
        exe = fake_lsp(self.tmp_path, "ty")
        spec = ServerSpec("ty", str(exe), (), frozenset({".py"}), {}, "builtin", initialization=init or {})
        found = LspServer(spec, self.workspace, dict(os.environ))
        self.made.append(found)
        return found


@pytest.fixture
def make(tmp_path: Path, workspace: Path) -> Iterator[Maker]:
    maker = Maker(tmp_path, workspace)
    yield maker
    for found in maker.made:
        found.kill()


@pytest.mark.parametrize(
    ("mode", "state", "count", "start_wait"),
    [
        ("push", "running", 2, 5),
        ("pull", "running", 2, 5),
        ("hostile", "running", 2, 5),  # a stale version, other files and one outside the workspace come first
        ("silent", "timed out", None, 5),
        ("spray", "running", 2, 5),  # other files keep publishing: this file's fresh result is still returned
        ("nover", "running", 2, 5),  # a server that publishes without a version
        ("initerror", "exited", None, 5),
        ("eof", "exited", None, 5),
        ("slowinit", "exited", None, 0.5),  # the start cap
    ],
)
async def test_diagnostics_by_mode(
    make: Maker, workspace: Path, monkeypatch: pytest.MonkeyPatch, mode: str, state: str, count: int | None, start_wait: float
) -> None:
    # Bug caught: a stale or foreign publication taken as the answer, or a bad server that hangs or fails the call.
    monkeypatch.setenv("FAKE_LSP_MODE", mode)
    monkeypatch.setenv("FAKE_LSP_DELAY", "30")
    server = make()
    found = await server.diagnostics(workspace / "a.py", "x = 1\n", wait=1.0, start_wait=start_wait)
    assert server.state == state
    assert (None if found is None else len(found)) == count
    if found:
        assert (found[0].line, found[0].column, found[0].severity, found[0].message, found[0].code) == (1, 5, 1, "bad thing", "E1")


async def test_a_bad_server_is_exited_and_never_restarted(make: Maker, workspace: Path, monkeypatch: pytest.MonkeyPatch, dump: Path) -> None:
    # Bug caught: a crash, bad frame or flood that hangs the call, or a server that is started again.
    for mode in ("crash", "garbage", "flood"):
        monkeypatch.setenv("FAKE_LSP_MODE", mode)
        server = make()
        assert await server.diagnostics(workspace / "a.py", "x\n", wait=1, start_wait=5) is None, mode
        assert server.state == "exited" and server.reason, mode
        before = dump.read_text()
        assert await server.diagnostics(workspace / "a.py", "y\n", wait=1, start_wait=5) is None
        assert dump.read_text() == before  # no new process, nothing sent


async def test_others_are_other_files_with_errors_sorted_and_limited(
    make: Maker, workspace: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Bug caught: the written file listed among the others, warnings shown, no limit, or an unstable order.
    monkeypatch.setenv("FAKE_LSP_MODE", "push")
    server = make()
    names = ["g.py", "f.py", "e.py", "d.py", "c.py", "b.py", "a.py"]
    for name in names:
        (workspace / name).write_text("x\n")
        await server.diagnostics(workspace / name, "x\n", wait=2, start_wait=5)
    shown = server.others(workspace / "a.py", 5)
    assert [p.name for p, _ in shown] == ["b.py", "c.py", "d.py", "e.py", "f.py"]
    assert all([d.severity for d in items] == [1] for _, items in shown)
    (workspace / "b.py").unlink()  # a file that is gone is not reported
    assert [p.name for p, _ in server.others(workspace / "a.py", 5)] == ["c.py", "d.py", "e.py", "f.py", "g.py"]
    # a pull server never refreshes the other files, so what it has stored for them is stale: none are reported
    monkeypatch.setenv("FAKE_LSP_MODE", "pull")
    pulled = make()
    for name in ("a.py", "b.py"):
        (workspace / name).write_text("x\n")
        await pulled.diagnostics(workspace / name, "x\n", wait=2, start_wait=5)
    assert pulled.others(workspace / "a.py", 5) == []


async def test_initialization_options_are_sent(make: Maker, workspace: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # Bug caught: `initialization` from the settings never reaching the server.
    out = tmp_path / "options.json"
    monkeypatch.setenv("FAKE_LSP_INIT_OPTIONS_FILE", str(out))
    server = make({"a": {"b": 1}})
    await server.diagnostics(workspace / "a.py", "x\n", wait=2, start_wait=5)
    assert json.loads(out.read_text()) == {"a": {"b": 1}}


async def test_stop_leaves_no_process(make: Maker, workspace: Path, dump: Path) -> None:
    # Bug caught: a server (or a helper in its group) outliving the run.
    server = make()
    await server.diagnostics(workspace / "a.py", "x\n", wait=2, start_wait=5)
    pids = {json.loads(line)["pid"] for line in dump.read_text().splitlines()}
    await server.stop()
    await assert_all_gone(*pids)
