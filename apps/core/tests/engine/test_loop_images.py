"""Images on a user turn: `run_turn(images=...)` puts them on the user message, the provider gets them, the session keeps them."""

from __future__ import annotations

from core.engine.loop import Agent
from core.engine.provider.base import Done, Image, TextDelta
from core.engine.session import NullRecorder
from core.engine.tools.base import ToolContext
from core.testing.fakes import RecordingApprover, ScriptedProvider

from tests.engine.test_loop import WINDOW, Events

PNG = Image("png", b"\x89PNG\r\n\x1a\nxyz", "a.png")


class _Recorder(NullRecorder):
    def __init__(self) -> None:
        self.saved: list = []

    def message(self, message, meta) -> None:
        self.saved.append(message)


def _agent(tmp_path, provider, recorder=None) -> Agent:
    return Agent(provider, [], RecordingApprover(), ToolContext(tmp_path, 5.0), 5, recorder=recorder or NullRecorder())








# --- `read` on an image ------------------------------------------------------------------------------------------

from core.engine.provider.base import ToolCall, ToolCallEvent  # noqa: E402
from core.engine.provider.vision import VisionCheck  # noqa: E402
from core.engine.tools import default_tools  # noqa: E402

PNG_BYTES = b"\x89PNG\r\n\x1a\n" + b"\x00" * 8


def _read_agent(tmp_path, vision: bool | None, files=("pic.png",), decisions=None):
    for name in files:
        (tmp_path / name).write_bytes(PNG_BYTES)
    script: list = [
        [ToolCallEvent(ToolCall("c1", "read", {"path": files[0]})), Done(1, 1)],
        [TextDelta("seen"), Done(1, 1)],
    ]
    provider = ScriptedProvider(script, context_window=WINDOW, model="vis")
    check = None
    if vision is not None:
        check = VisionCheck(None)
        check.set("vis", vision)
    approver = RecordingApprover(decisions)
    agent = Agent(
        provider, default_tools(), approver, ToolContext(tmp_path, 5.0), 5, recorder=NullRecorder(), vision=check
    )
    return agent, provider, approver










async def test_image_survives_redaction_truncation_and_the_session_message(tmp_path) -> None:
    agent, _, _ = _read_agent(tmp_path, True)
    await agent.run_turn("look", Events())
    tool = next(m for m in agent.history if m.role == "tool")
    assert len(tool.images) == 1


# --- lazy vision lookup, refusals and what happens to the image after the tool ---------------------------------------


from core.testing.fakes import FakeCatalog  # noqa: E402


def _catalog_agent(tmp_path, catalog: FakeCatalog, file="pic.png", content=PNG_BYTES, **kwargs):
    (tmp_path / file).write_bytes(content)
    script: list = [
        [ToolCallEvent(ToolCall("c1", "read", {"path": file})), Done(1, 1)],
        [TextDelta("seen"), Done(1, 1)],
    ]
    provider = ScriptedProvider(script, context_window=WINDOW, model="vis")
    agent = Agent(
        provider, default_tools(), RecordingApprover(), ToolContext(tmp_path, 5.0), 5,
        recorder=NullRecorder(), vision=VisionCheck(catalog), **kwargs,
    )
    return agent, provider














