from __future__ import annotations

from typing import Any

from core.engine.workflows.estimates import unit
from core.engine.workflows.model import PlannedCall


def pc(tool: str, args: dict[str, Any] | None = None, key: str = "k") -> PlannedCall:
    return PlannedCall(key, key, None, tool, args or {}, "d")


def reel(scenes: int) -> list[PlannedCall]:
    img = {"width": 576, "height": 1024}
    return [
        *(pc("generate_image", img, f"pic/{i}") for i in range(scenes)),
        *(pc("speak", {}, f"voice/{i}") for i in range(scenes)),
        pc("assemble_video", {"scenes": [{}] * scenes}, "video"),
    ]
















# --- upscale_image is per output pixel ---------------------------------------------------------


def test_upscale_unit_is_the_output_pixels_of_the_source_when_it_is_known() -> None:
    seen: list[dict[str, Any]] = []

    def pixels(args: dict[str, Any]) -> int | None:
        seen.append(args)
        return 1024 * 1024

    assert unit("upscale_image", {"scale": 2}, pixels) == ("upscale_image", float(1024 * 1024))
    assert seen == [{"scale": 2}]




