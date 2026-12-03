"""The pure parts of `lsp` navigation: locating the symbol, parsing locations, rendering them."""

from __future__ import annotations

import time
from pathlib import Path

import pytest
from core.engine.guardrails.setup import Guardrails
from core.engine.guardrails.setup import prepare as prepare_guard
from core.engine.lsp.navigate import Loc, locate_symbol, parse_locations, render


@pytest.fixture
def workspace(tmp_path: Path) -> Path:
    root = tmp_path / "ws"
    root.mkdir()
    (root / "a.py").write_text("import os\n\ndef foo():\n    return 1\n")
    (root / ".env").write_text("SECRET=1\n")
    return root.resolve()


@pytest.fixture
def guard(workspace: Path, tmp_path: Path) -> Guardrails:
    return prepare_guard(workspace, None, None, {}, home=tmp_path / "home")


def loc(uri: Path, line: int, char: int = 0) -> dict[str, object]:
    return {"uri": uri.as_uri(), "range": {"start": {"line": line, "character": char}, "end": {"line": line, "character": char + 1}}}


# -- locate_symbol ------------------------------------------------------------------------------------------------














# -- parse_locations ----------------------------------------------------------------------------------------------






def test_parse_drops_and_counts_outside_protected_and_non_file(workspace: Path, guard: Guardrails) -> None:
    got = [
        loc(Path("/etc/passwd"), 0),
        loc(workspace / ".env", 0),
        {"uri": f"{workspace.as_uri()}/../../etc/passwd", "range": {"start": {"line": 0, "character": 0}}},
        {"uri": "https://example.com/a.py", "range": {"start": {"line": 0, "character": 0}}},
        loc(workspace / "a.py", 2),
    ]
    assert parse_locations(got, workspace, guard) == ([Loc(workspace / "a.py", 2, 0)], 4)






def sym(path: Path, name: str, kind: object, line: int | None = 0, char: int = 0) -> dict[str, object]:
    location: dict[str, object] = {"uri": path.as_uri()}
    if line is not None:
        location["range"] = {"start": {"line": line, "character": char}, "end": {"line": line, "character": char + 1}}
    return {"name": name, "kind": kind, "location": location}


















# -- render -------------------------------------------------------------------------------------------------------












def test_locate_and_render_a_ten_thousand_line_file_is_fast(workspace: Path, guard: Guardrails) -> None:
    body = "".join(f"line {n} value\n" for n in range(10_000)) + "target = 1\n"
    (workspace / "big.py").write_text(body)
    start = time.perf_counter()
    found = locate_symbol(body, "target", None, "big.py")
    assert isinstance(found, tuple)
    render("ty", [Loc(workspace / "big.py", n, 0) for n in range(50)], 0, [], workspace, guard)
    assert time.perf_counter() - start < 0.05
