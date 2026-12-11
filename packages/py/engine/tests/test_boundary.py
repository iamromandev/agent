"""The engine must never import from what depends on it: apps/cli (`src`) or a plugin (`media`, `image`, `web`, `memory`); the CLI package never imports a plugin either."""

from __future__ import annotations

import ast
from pathlib import Path

PACKAGE = Path(__file__).resolve().parents[1] / "src" / "engine"
CLI_PACKAGE = Path(__file__).resolve().parents[4] / "apps" / "cli" / "src"


FORBIDDEN = ("src", "media", "image", "web", "memory", "format_plugin", "lsp_plugin", "workflows_plugin")
PLUGINS = ("media", "image", "web", "memory", "format_plugin", "lsp_plugin", "workflows_plugin")


def _is_forbidden(name: str) -> bool:
    return any(name == top or name.startswith(top + ".") for top in FORBIDDEN)


def _imports_cli(tree: ast.AST) -> list[str]:
    found: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            found += [a.name for a in node.names if _is_forbidden(a.name)]
        elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module and _is_forbidden(node.module):
            found.append(node.module)
    return found


def test_no_module_in_engine_imports_cli() -> None:
    offenders = {}
    for path in sorted(PACKAGE.rglob("*.py")):
        bad = _imports_cli(ast.parse(path.read_text(), filename=str(path)))
        if bad:
            offenders[str(path.relative_to(PACKAGE))] = bad
    assert offenders == {}


def test_no_module_in_the_cli_package_imports_a_plugin() -> None:
    offenders = {}
    for path in sorted(CLI_PACKAGE.rglob("*.py")):
        bad = [n for n in _imports_cli(ast.parse(path.read_text(), filename=str(path))) if n.split(".")[0] in PLUGINS]
        if bad:
            offenders[str(path.relative_to(CLI_PACKAGE))] = bad
    assert offenders == {}


def test_boundary_rejects_plugin_imports() -> None:
    tree = ast.parse("import media\nfrom media.tools.core import x\nimport engine.media\nimport image.clients.mflux\nfrom image import tools\nimport web.main")
    assert _imports_cli(tree) == ["media", "media.tools.core", "image.clients.mflux", "image", "web.main"]
