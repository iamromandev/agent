"""The /init command: a normal turn with a built-in prompt, its guards and its closing notice (R11-R14, AC12-AC15)."""

from __future__ import annotations

from core.engine.provider.base import Done, TextDelta, ToolCall, ToolCallEvent
from src.tui.widgets.transcript import NoticeEntry

from tests.tui.conftest import AppFactory, scripted, settled, type_and_send

PLAN_REFUSAL = "/init needs BUILD mode — press Tab to switch"
WRITE = ToolCallEvent(ToolCall("w1", "write", {"path": "AGENTS.md", "content": "# Project\n\nUse make test.\n"}))
REPLY = [TextDelta("ok"), Done(1, 1)]


def _notices(app) -> list[str]:
    return [e.text for e in app.query(NoticeEntry)]


def _last_user(app) -> str:
    return scripted(app).requests[0][0][-1].content


async def test_an_error_building_the_prompt_is_a_notice_and_starts_nothing(
    make_app: AppFactory, monkeypatch
) -> None:
    app = make_app([REPLY])
    async with app.run_test() as pilot:
        await settled(app)

        def boom() -> str:
            raise OSError("disk gone")

        monkeypatch.setattr(app, "_init_prompt", boom)
        await type_and_send(pilot, "/init")
        await settled(app)
        await pilot.pause()

        assert "Could not start /init: disk gone" in _notices(app)[-1]
        assert scripted(app).requests == [] and not app.host.turn_active and not app.host.switching
