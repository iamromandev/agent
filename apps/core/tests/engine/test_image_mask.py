"""Region shapes for a masked edit_image: parsing, bounds and the dialog line (R1, R4, R8, AC7)."""

from __future__ import annotations

import pytest
from core.engine.image_mask import parse_region


def rect(x: int = 0, y: int = 0, w: int = 10, h: int = 10) -> dict[str, object]:
    return {"shape": "rect", "x": x, "y": y, "w": w, "h": h}




@pytest.mark.parametrize(
    "value",
    ["x"],
)
def test_an_invalid_region_is_a_message(value: object) -> None:
    got = parse_region(value)
    assert isinstance(got, str)
    assert got






