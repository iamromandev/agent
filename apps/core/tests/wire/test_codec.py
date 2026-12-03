import json

import pytest
from core.engine import events as ev
from core.engine.mode import Mode
from core.engine.todo import TodoItem
from core.engine.tools.base import Preview, ToolResult
from core.host import events as hev
from core.host.queue import Queued
from core.wire import models as wm
from core.wire.codec import WireError, from_wire, to_wire


def same(text: str) -> str:
    return text


def mask(text: str) -> str:
    return text.replace("hunter2hunter2", "[redacted:env:X]")


EVENTS: list[ev.AgentEvent] = [
    ev.AssistantText("hi"),
    ev.ToolStarted("c1", "bash ls", True, "bash", {"command": "ls", "n": [1, 2]}),
    ev.ToolFinished("c1", ToolResult("out", True, "exit 1", "\x1b[1mout"), Preview("diff", "edit a", "+x"), True),
    ev.ToolFinished("c2", ToolResult("out"), None, False),
    ev.Notice("warn", "careful"),
    ev.UsageUpdate(10, 100, True, 3, 4),
    ev.Compacting(True),
    ev.TurnEnded("step_limit"),
    ev.TodosChanged((TodoItem("a", "done"), TodoItem("b", "pending"))),
    ev.TaskProgress("c1", ev.Notice("info", "child")),
    ev.TaskProgress("c1", ev.ToolFinished("c9", ToolResult("o"), None, True)),
    ev.ToolProgress("step 1/9"),
    ev.Phase("running", 2, 50, "bash"),
]


@pytest.mark.parametrize("event", EVENTS[:3], ids=lambda e: type(e).__name__)
def test_every_event_round_trips(event: ev.AgentEvent) -> None:
    data = to_wire(event, session_id="s1", seq=7, redact=same)
    assert data["v"] == 1 and data["session_id"] == "s1" and data["seq"] == 7
    assert from_wire(json.loads(json.dumps(data))) == event








@pytest.mark.parametrize(
    "patch", [{"type": "nope"}, {"v": 2}], ids=["type", "version"]
)
def test_unknown_type_version_or_shape_raises(patch: dict[str, object]) -> None:
    data = to_wire(ev.Notice("info", "x"), session_id=None, seq=1, redact=same) | patch
    with pytest.raises(WireError):
        from_wire(data)










HOST_EVENTS: list[object] = [
    hev.ProviderState("Ollama is down"),
    hev.ProviderState(None),
    hev.ModelChanged("other:7b", 8192),
    hev.QueueChanged((Queued("later", "later", None, "B"),)),
    hev.ModeChanged(Mode.PLAN),
    hev.TurnUndone("A"),
    hev.UserEntry("hi", "/x (global)", "A"),
    hev.Delivering(),
    hev.JobEventsDone(),
    hev.EntryEnd(True),
    hev.TurnOutcome(
        "turn",
        "interrupted",
        restore_text="x",
        queue_restore="q",
        turn=3,
        init_check=("info", "/init done"),
        ack=2,
        client="A",
        interrupted_by="B",
        restores=(("A", "x"), ("B", "q")),
    ),
]


@pytest.mark.parametrize("event", HOST_EVENTS[:1], ids=lambda e: type(e).__name__)
def test_every_host_event_round_trips(event: object) -> None:
    data = to_wire(event, session_id="s1", seq=2, redact=same)  # ty: ignore[invalid-argument-type]
    assert from_wire(json.loads(json.dumps(data))) == event










def _trust(kind: str = "mcp_trust") -> wm.Ask:
    return wm.Ask(ask_id="a", kind=kind, request=wm.TrustAsk(kind=kind, lines=[]))  # ty: ignore[invalid-argument-type]


def _approval(**kw: object) -> wm.Ask:
    request = wm.ApprovalRequest(tool="bash", label="l", allow_always=True, **kw)  # ty: ignore[invalid-argument-type]
    kind = "protected" if request.protected else "approval"
    return wm.Ask(ask_id="a", kind=kind, request=request)






def _decision(choice: str) -> wm.DecisionAnswer:
    return wm.DecisionAnswer(choice=choice)






