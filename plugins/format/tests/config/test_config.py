"""Reading the `format` key: the switch, the built-in table, the prettier gate, overrides and bad entries."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from format_plugin.config.table import FormatSetup, read_format


def found(*names: str):
    def which(name: str) -> str | None:
        return f"/bin/{name}" if name in names else None

    return which


def names(setup: FormatSetup) -> list[str]:
    return [s.name for s in setup.formatters]


def program(folder: Path, name: str) -> str:
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / name
    path.write_text("#!/bin/sh\n")
    path.chmod(0o755)
    return str(path)


def prettier_source(workspace: Path) -> str:
    """The source of the built-in prettier a global `format: true` finds on PATH in this workspace."""
    setup = read_format({"format": True}, None, workspace, which=found("prettier"))
    [spec] = [s for s in setup.formatters if s.name == "prettier"]
    return spec.source


@pytest.mark.parametrize(
    ("files", "expected"),
    [
        ({"prettier.config.js": "module.exports = {};\n"}, "project"),
        ({".prettierrc": '{"plugins": ["./p.js"]}'}, "project"),
        ({"package.json": json.dumps({"prettier": "@acme/prettier-config"})}, "project"),
        ({"package.json": json.dumps({"prettier": {"semi": False}})}, "global"),
        ({".prettierrc.json": '{"semi": false}'}, "global"),
    ],
)
def test_prettier_is_project_sourced_only_when_its_config_can_run_code(files: dict[str, str], expected: str, workspace: Path) -> None:
    # Bug caught: a config that loads code (or a plugin) counted as plain data, so it runs under the global trust.
    for name, text in files.items():
        (workspace / name).write_text(text)
    assert prettier_source(workspace) == expected


def test_a_prettier_in_the_workspace_is_project_sourced_even_with_a_data_config(workspace: Path) -> None:
    (workspace / ".prettierrc.json").write_text('{"semi": false}')
    program(workspace / "node_modules" / ".bin", "prettier")
    assert prettier_source(workspace) == "project"


def test_a_program_is_identified_without_the_path_that_resolved_it(workspace: Path) -> None:
    setup = read_format({"format": True}, None, workspace, which=found("ruff"))
    [ruff] = setup.formatters
    assert ruff.argv[0] == "/bin/ruff" and ruff.ident == "ruff"
