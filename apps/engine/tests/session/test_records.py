from __future__ import annotations

import json
from typing import Any

import pytest
from sdk.provider import Image, Message
from src.session.records import (
    CHOSEN_TITLE_LIMIT,
    RecordError,
    SessionHeader,
    ToolMeta,
    clean_title,
    dumps,
    fork_title,
    message_from_obj,
    message_to_obj,
)

AC3_TEXT = "  Add   a --verbose\nflag to health check and also update the docs please  "


def roundtrip(message: Message, meta: ToolMeta | None = None) -> tuple[Message, ToolMeta | None]:
    obj = json.loads(dumps(message_to_obj(message, meta)))
    return message_from_obj(obj)


# --- chosen titles (R2) and fork titles (R6) ----------------------------------------------------


def test_clean_title_collapses_whitespace_and_trims_the_ends() -> None:
    assert clean_title("  fix   the\nbug  ") == "fix the bug"


def test_clean_title_of_only_spaces_is_empty() -> None:
    assert clean_title("   \n\t ") == ""


def test_fork_title_adds_the_suffix() -> None:
    assert fork_title("a bug") == "a bug (fork)"


def test_fork_title_of_a_chosen_limit_title_is_cut_to_the_limit() -> None:
    title = "x" * CHOSEN_TITLE_LIMIT
    assert len(fork_title(title)) == CHOSEN_TITLE_LIMIT
    assert fork_title(title) == title
    assert fork_title("y" * 195) == "y" * 195 + " (fork)"[: CHOSEN_TITLE_LIMIT - 195]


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
