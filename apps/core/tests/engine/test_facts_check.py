"""check_commands, check_notice and init_check (R11-R13, AC10-AC13)."""

from __future__ import annotations

from pathlib import Path

import pytest
from core.engine.facts import CheckResult, check_commands, scan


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


@pytest.fixture
def ws2(tmp_path: Path) -> Path:
    return _tree(
        tmp_path,
        {
            "makefile": "test:\nbuild:\n",
            "cli/makefile": "check:\nrun:\n",
            "ui/package.json": '{"scripts": {"dev": "x", "web:test": "y"}}',
            "ui/bun.lock": "",
        },
    )


def _check(ws: Path, text: str) -> CheckResult:
    return check_commands(text, scan(ws))










def test_a_workspace_filter_with_a_value_is_not_checked(ws: Path) -> None:
    assert _check(ws, "`npm run -w x build`") == CheckResult(0, ())




# check_notice and init_check










# Review fixes: shell reading of commands

NONE = CheckResult(0, ())












# fences


# trailing punctuation


# Re-review fixes




@pytest.mark.parametrize("form", ["pushd"])
def test_pushd_popd_and_dirs_make_the_folder_unknown(ws2: Path, form: str) -> None:
    assert _check(ws2, f"`{form} cli && make check && popd && make test`") == NONE








