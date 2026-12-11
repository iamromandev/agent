"""The media plugin depends only on the SDK: no file under it imports the engine package `engine`."""

from __future__ import annotations

import ast
from pathlib import Path

FORBIDDEN = {"engine", "src", "image", "web", "memory", "format_plugin", "lsp_plugin", "workflows_plugin"}
ROOT = Path(__file__).resolve().parents[1]


def _src_imports(tree: ast.AST) -> list[str]:
    found: list[str] = []
    for node in ast.walk(tree):  # every level: module, function and TYPE_CHECKING blocks
        if isinstance(node, ast.Import):
            found += [a.name for a in node.names if a.name.split(".")[0] in FORBIDDEN]
        elif isinstance(node, ast.ImportFrom) and node.level == 0 and (node.module or "").split(".")[0] in FORBIDDEN:
            found.append(node.module or "")
    return found


def test_no_media_file_imports_a_sibling() -> None:
    offenders = {}
    for folder in ("src/media", "tests"):
        for path in sorted((ROOT / folder).rglob("*.py")):
            bad = _src_imports(ast.parse(path.read_text(), filename=str(path)))
            if bad:
                offenders[str(path.relative_to(ROOT))] = bad
    assert offenders == {}


def test_scan_catches_nested_imports() -> None:
    tree = ast.parse("def f():\n    from engine.loop import Agent\nimport engine\n")
    assert sorted(_src_imports(tree)) == ["engine", "engine.loop"]
