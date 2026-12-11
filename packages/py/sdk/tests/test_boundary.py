"""The SDK owns the plugin contract: it must never import the engine, the CLI or a plugin, and nothing may re-export
what moved into it."""

from __future__ import annotations

import ast
import os
import re
import subprocess
import sys
from pathlib import Path

SDK_ROOT = Path(__file__).resolve().parents[1]
PACKAGE = SDK_ROOT / "src" / "sdk"
REPO = SDK_ROOT.parents[2]
FORBIDDEN = ("engine", "src", "media", "image", "web", "memory", "format_plugin", "lsp_plugin", "workflows_plugin")
OLD_PATHS = (
    "engine.text",
    "engine.env",
    "engine.process",
    "engine.provider.base",
    "engine.provider.images",
    "engine.provider.models",
    "engine.guardrails",
    "engine.tools.base",
    "engine.tools.paths",
    "engine.tools.protected",
    "engine.tools.text",
    "engine.tools.outputs",
    "engine.image_inputs",
)


def _is_forbidden(name: str) -> bool:
    return any(name == top or name.startswith(top + ".") for top in FORBIDDEN)


def _forbidden_imports(tree: ast.AST) -> list[str]:
    found: list[str] = []
    for node in ast.walk(tree):  # every level: module, function and TYPE_CHECKING blocks
        if isinstance(node, ast.Import):
            found += [a.name for a in node.names if _is_forbidden(a.name)]
        elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module and _is_forbidden(node.module):
            found.append(node.module)
    return found


def test_no_sdk_module_imports_engine_cli_or_a_plugin() -> None:
    offenders = {}
    for path in sorted(PACKAGE.rglob("*.py")):
        bad = _forbidden_imports(ast.parse(path.read_text(), filename=str(path)))
        if bad:
            offenders[str(path.relative_to(PACKAGE))] = bad
    assert offenders == {}


def test_scan_catches_nested_and_type_checking_imports() -> None:
    tree = ast.parse(
        "from typing import TYPE_CHECKING\nif TYPE_CHECKING:\n    from engine.events import X\n"
        "def f():\n    import media.tools.core\n    from src import app\n    import image.clients.mflux\n    import web.main\n"
    )
    assert _forbidden_imports(tree) == ["engine.events", "media.tools.core", "src", "image.clients.mflux", "web.main"]


def test_importing_the_sdk_loads_no_engine_module() -> None:
    code = (
        "import sdk.tools.base, sdk.plugins, sdk.helper, sdk.hfcache, sdk.image_inputs, sdk.guardrails.setup; "
        "import sys; print([m for m in sys.modules if m == 'engine' or m.startswith('engine.')])"
    )
    env = {**os.environ, "PYTHONPATH": str(SDK_ROOT / "src")}
    done = subprocess.run(
        [sys.executable, "-I", "-c", code], cwd=SDK_ROOT, env=env, capture_output=True, text=True, check=True
    )
    assert done.stdout.strip() == "[]"


def test_no_importer_uses_a_moved_module_path() -> None:
    pattern = re.compile(r"\b(" + "|".join(re.escape(p) for p in OLD_PATHS) + r")(?![\w])")
    hits: list[str] = []
    for top in ("packages/py/engine", "apps/cli", "plugins/media", "plugins/image"):
        for path in (REPO / top).rglob("*.py"):
            if ".venv" in path.parts:
                continue
            for number, line in enumerate(path.read_text().splitlines(), 1):
                if pattern.search(line):
                    hits.append(f"{path.relative_to(REPO)}:{number}: {line.strip()}")
    assert hits == []
