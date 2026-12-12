"""Runs the real console entry (`image.main.main`) as a subprocess on stdio, with a fake mflux found in place of the real one."""

from __future__ import annotations

import sys
from pathlib import Path

from mcp.client.stdio import StdioServerParameters

from image.clients import mflux as gen
from image.testing import fake_mflux

# `find_mflux` is the only thing replaced: it answers with the fakes in `argv[1]` (or none for `none`).
LAUNCHER = """
import sys
from pathlib import Path
from image.clients import mflux as gen

folder = sys.argv[1]
if folder == "none":
    gen.find_mflux = lambda *a, **k: None
else:
    gen.find_mflux = lambda *a, command=gen.COMMAND, **k: Path(folder) / command
from image.main import main
main(sys.argv[2:])
"""


def fakes(tmp_path: Path) -> Path:
    """A folder with a fake mflux for each of the three commands."""
    folder = tmp_path / "bin"
    folder.mkdir()
    for name in (gen.COMMAND, gen.EDIT_COMMAND, gen.UPSCALE_COMMAND):
        fake_mflux(folder, name)
    return folder


def command(tmp_path: Path, folder: Path | str, *args: str) -> tuple[str, list[str]]:
    script = tmp_path / "launcher.py"
    script.write_text(LAUNCHER)
    return sys.executable, [str(script), str(folder), *args]


def params(tmp_path: Path, workspace: Path, folder: Path | str, **env: str) -> StdioServerParameters:
    program, args = command(tmp_path, folder)
    return StdioServerParameters(
        command=program,
        args=args,
        cwd=workspace,
        env={"HF_HUB_CACHE": str(tmp_path / "hub"), "XDG_DATA_HOME": str(tmp_path / "xdg"), **env},
    )
