"""Runs the real console entry (`media.main.main`) as a subprocess on stdio, with fake engines found in place of the real ones."""

from __future__ import annotations

import sys
from pathlib import Path

from mcp.client.stdio import StdioServerParameters

from media.testing import fake_ffmpeg, fake_media, fake_speech

# The finders and the two helper scripts are the only things replaced: `argv[1]` is the folder of fakes (or `none`).
LAUNCHER = """
import sys
from pathlib import Path
from media.tools import core, media as tools

folder = sys.argv[1]
if folder == "none":
    core.find_speech = lambda *a, **k: None
    core.find_ffmpeg = lambda *a, **k: None
else:
    root = Path(folder)
    core.find_speech = lambda *a, **k: root / "speech_helper.py"
    core.find_ffmpeg = lambda *a, **k: root / "ffmpeg-fake"
    core.MEDIA_HELPER = tools.MEDIA_HELPER = root / "media_helper.py"
    tools.SPEECH_HELPER = root / "speech_helper.py"
from media.main import main
main(sys.argv[2:])
"""


def fakes(tmp_path: Path) -> Path:
    folder = tmp_path / "bin"
    folder.mkdir()
    fake_speech(folder)
    fake_ffmpeg(folder)
    fake_media(folder)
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
