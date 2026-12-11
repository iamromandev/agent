"""check_commands, check_notice and init_check (R11-R13, AC10-AC13)."""

from __future__ import annotations

from pathlib import Path

import pytest

from engine.facts import CheckResult, check_commands, scan


def _tree(root: Path, files: dict[str, str]) -> Path:
    for name, text in files.items():
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text)
    return root


@pytest.fixture
def ws(tmp_path: Path) -> Path:
    return _tree(
        tmp_path,
        {
            "makefile": "test:\ncheck:\ncli-run:\n",
            "cli/makefile": "check-ci:\ntest:\n",
            "ui/package.json": '{"scripts": {"web:test": "x", "build": "y"}}',
            "ui/bun.lock": "",
            "web/makefile": "",
            "web/package.json": '{"scripts": {"dev": "x"}}',
            "empty/placeholder.txt": "",
        },
    )


def _check(ws: Path, text: str) -> CheckResult:
    return check_commands(text, scan(ws))
