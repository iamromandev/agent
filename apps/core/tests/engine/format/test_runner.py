"""FormatHub.format: the note counts, failures and restore, the timeout, and the files it never touches."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import pytest
from core.engine.format.config import FormatSetup, FormatterSpec
from core.engine.format.runner import FormatHub
from core.engine.guardrails.setup import Guardrails
from core.engine.lsp.config import Source, take_fingerprint
from core.testing.format_fakes import fake_formatter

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






@pytest.mark.parametrize("mode", ["fail"])
async def test_a_failing_formatter_leaves_the_written_bytes(tmp_path: Path, workspace: Path, mode: str) -> None:
    path, data = put(workspace)
    [outcome] = await hub_for(tmp_path, workspace, mode).format(path, data)
    assert path.read_bytes() == data and outcome.changed_lines == 0 and outcome.error
    assert ("boom" in outcome.error) == (mode == "fail")


















