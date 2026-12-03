"""The ffmpeg command lines of assemble_video: one per scene and the final join. Built only from numbers, the motion
enum and fixed names."""

from __future__ import annotations

import pytest
from core.engine.media import scene_argv

FF = "/x/ffmpeg"
HEAD = [FF, "-nostdin", "-hide_banner", "-loglevel", "error", "-y"]
TAIL = "d=1:s=1080x1920:fps=30,format=yuv420p"
SCALE = "scale=2484:4416:flags=lanczos"


def _filter(argv: list[str]) -> str:
    return argv[argv.index("-filter_complex") + 1]




@pytest.mark.parametrize(
    "motion, z, x",
    [("zoom-in", "1+0.15*on/90", "iw/2-(iw/zoom/2)")],
)
def test_the_zoompan_expression_of_each_motion(motion: str, z: str, x: str) -> None:
    expected = f"[0:v]{SCALE},zoompan=z='{z}':x='{x}':y='ih/2-(ih/zoom/2)':{TAIL}[v]"
    assert _filter(scene_argv(FF, 0, 3.0, motion, False)) == expected










def _inputs(argv: list[str]) -> list[str]:
    return [argv[at + 1] for at, arg in enumerate(argv) if arg == "-i"]


















