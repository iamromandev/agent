"""FormatHub.format: the note counts, failures and restore, the timeout, and the files it never touches."""

from __future__ import annotations

import os
from collections.abc import Callable
from pathlib import Path

import pytest
from sdk.guardrails.setup import Guardrails
from sdk.programs import take_fingerprint

from format_plugin.clients.runner import FILE_LIMIT, FormatHub
from format_plugin.config.table import FormatSetup, FormatterSpec, Source
from format_plugin.testing import fake_formatter

EXTS = frozenset({".txt", ".pem"})


@pytest.fixture
def workspace(tmp_path: Path) -> Path:
    root = tmp_path / "ws"
    root.mkdir()
    return root.resolve()


def hub_for(
    tmp_path: Path, workspace: Path, mode: str, *, timeout: float = 5, args: tuple[str, ...] = ("{file}",), env: dict[str, str] | None = None,
    source: Source = "global", fingerprint: bool = False, project_active: Callable[[], bool] = lambda: True
) -> FormatHub:
    folder = tmp_path / "bin"
    folder.mkdir(exist_ok=True)
    program = str(fake_formatter(folder, "fmt", mode))
    spec = FormatterSpec("fmt", (program, *args), EXTS, env or {}, source, take_fingerprint(program) if fingerprint else None)
    return FormatHub(FormatSetup(True, (spec,), (), ()), workspace, Guardrails.off(workspace), timeout=timeout, project_active=project_active)


def put(workspace: Path, name: str = "a.txt", text: str = "hello\nworld\n") -> tuple[Path, bytes]:
    path = workspace / name
    path.write_text(text)
    return path, text.encode()


async def test_a_failing_formatter_leaves_the_written_bytes(tmp_path: Path, workspace: Path) -> None:
    path, data = put(workspace)
    [outcome] = await hub_for(tmp_path, workspace, "fail").format(path, data)
    assert path.read_bytes() == data and outcome.changed_lines == 0 and outcome.error and "boom" in outcome.error


async def test_a_program_in_the_workspace_that_changed_since_launch_is_not_run(tmp_path: Path, workspace: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # Bug caught: running a repository program that was swapped after its fingerprint was taken at launch.
    dump = tmp_path / "dump.jsonl"
    monkeypatch.setenv("FAKE_FORMAT_DUMP", str(dump))
    hub = hub_for(tmp_path, workspace, "upper", source="project", fingerprint=True)
    program = tmp_path / "bin" / "fmt"
    program.write_text(program.read_text() + "# swapped\n")
    path, data = put(workspace)
    [outcome] = await hub.format(path, data)
    assert outcome.error == "the program changed since launch; not run" and not dump.exists() and path.read_bytes() == data


def _make_file(kind: str, workspace: Path, tmp_path: Path) -> tuple[Path, bytes]:
    """A `.txt` (or `.pem`) file in the state `kind`, and the bytes the tool claims to have written."""
    path, data = put(workspace, "a.pem" if kind == "protected" else "a.txt")
    if kind == "symlink":
        real = workspace / "real.txt"
        path.rename(real)
        path.symlink_to(real)
    elif kind == "outside":
        outside = tmp_path / "outside.txt"
        outside.write_bytes(data)
        path.unlink()
        path = outside
    elif kind == "hardlink":
        os.link(path, workspace / "other.txt")
    elif kind == "large":
        data = b"x" * (FILE_LIMIT + 1)
        path.write_bytes(data)
    elif kind == "differs":
        path.write_bytes(b"changed meanwhile\n")
    return path, data


@pytest.mark.parametrize("kind", ["symlink", "outside", "hardlink", "protected", "large", "differs"])
async def test_a_file_that_is_not_safe_to_format_is_left_as_written_and_no_formatter_runs(
    kind: str, tmp_path: Path, workspace: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Bug caught: a formatter pointed at a symlink, an outside file, a shared inode, a secret or a file that changed.
    dump = tmp_path / "dump.jsonl"
    monkeypatch.setenv("FAKE_FORMAT_DUMP", str(dump))
    path, data = _make_file(kind, workspace, tmp_path)
    before = path.read_bytes()
    assert await hub_for(tmp_path, workspace, "upper").format(path, data) == []
    assert not dump.exists() and path.read_bytes() == before
