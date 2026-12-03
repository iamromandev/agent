"""Reading the `format` key: the switch, the built-in table, the prettier gate, overrides and bad entries."""

from __future__ import annotations

from pathlib import Path

from core.engine.format.config import FormatSetup, read_format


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


















def prettier_spec(workspace: Path):
    return read_format({"format": True}, None, workspace, which=found("prettier")).formatters[0]










