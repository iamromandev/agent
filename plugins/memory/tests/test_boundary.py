"""The memory plugin depends only on the SDK: no file under it imports the engine (`engine`), the CLI or another plugin."""

from __future__ import annotations

import ast
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FORBIDDEN = {"engine", "src", "media", "image", "web", "format_plugin", "lsp_plugin", "workflows_plugin"}


def _forbidden_imports(tree: ast.AST) -> list[str]:
    found: list[str] = []
    for node in ast.walk(tree):  # every level: module, function and TYPE_CHECKING blocks
        if isinstance(node, ast.Import):
            found += [a.name for a in node.names if a.name.split(".")[0] in FORBIDDEN]
        elif isinstance(node, ast.ImportFrom) and node.level == 0 and (node.module or "").split(".")[0] in FORBIDDEN:
            found.append(node.module or "")
    return found


def test_no_memory_file_imports_the_engine_cli_or_another_plugin() -> None:
    offenders = {}
    for folder in ("src/memory", "tests"):
        for path in sorted((ROOT / folder).rglob("*.py")):
            bad = _forbidden_imports(ast.parse(path.read_text(), filename=str(path)))
            if bad:
                offenders[str(path.relative_to(ROOT))] = bad
    assert offenders == {}


def test_scan_catches_nested_imports() -> None:
    tree = ast.parse("def f():\n    from engine.loop import Agent\nimport src.x\nimport media\nimport image\nimport web\nimport format_plugin\n")
    assert sorted(_forbidden_imports(tree)) == ["engine.loop", "format_plugin", "image", "media", "src.x", "web"]
