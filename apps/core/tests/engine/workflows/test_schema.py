from __future__ import annotations

from typing import Any

from core.engine.workflows.schema import validate

SCENES: dict[str, Any] = {
    "type": "object",
    "properties": {
        "scenes": {
            "type": "array",
            "minItems": 1,
            "maxItems": 3,
            "items": {
                "type": "object",
                "properties": {"text": {"type": "string", "minLength": 1, "maxLength": 5}},
                "required": ["text"],
                "additionalProperties": False,
            },
        }
    },
    "required": ["scenes"],
}












def test_array_bounds() -> None:
    assert validate(SCENES, {"scenes": []}) == "$.scenes: needs at least 1 items"
    too_many = {"scenes": [{"text": "a"}] * 4}
    assert validate(SCENES, too_many) == "$.scenes: needs at most 3 items"




























