from __future__ import annotations

import json
from typing import Any

import pytest
from core.engine.provider.base import Image, Message
from core.engine.session.records import (
    RecordError,
    SessionHeader,
    ToolMeta,
    dumps,
    message_from_obj,
    message_to_obj,
)

AC3_TEXT = "  Add   a --verbose\nflag to health check and also update the docs please  "


def roundtrip(message: Message, meta: ToolMeta | None = None) -> tuple[Message, ToolMeta | None]:
    obj = json.loads(dumps(message_to_obj(message, meta)))
    return message_from_obj(obj)


@pytest.mark.parametrize(
    "obj",
    [{"type": "session", "version": 1, "id": "a", "workspace": 3, "created_at": "x"}],
)
def test_header_from_obj_rejects_malformed_objects(obj: Any) -> None:
    with pytest.raises(RecordError):
        SessionHeader.from_obj(obj)






# --- images -----------------------------------------------------------------------------------

PNG = b"\x89PNG\r\n\x1a\n" + b"data"






def test_images_round_trip() -> None:
    images = (Image("png", PNG, "a.png"), Image("jpeg", b"\xff\xd8\xffx", "clipboard"))
    message, _ = roundtrip(Message("tool", "image a.png", tool_call_id="c", name="read", images=images))
    assert message.images == images




def _record(images: Any) -> dict[str, Any]:
    return {"type": "message", "role": "user", "content": "x", "images": images}






STAMP = "2026-11-12T15:03:18Z"
