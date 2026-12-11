import json

from sdk.events import ToolProgress
from sdk.tools.base import Preview, ToolResult

from engine import events as ev
from engine.host import events as hev
from engine.host.queue import Queued
from engine.mode import Mode
from engine.todo import TodoItem
from engine.wire.codec import from_wire, to_wire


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
    ToolProgress("step 1/9"),
    ev.Phase("running", 2, 50, "bash"),
]


def test_agent_events_round_trip_and_a_secret_in_args_or_a_diff_preview_is_redacted_on_the_wire() -> None:
    # Bug caught: a codec branch drops a field on decode, or a tool-call arg / diff preview leaves the host unredacted.
    failures = []
    for event in EVENTS:
        data = to_wire(event, session_id="s1", seq=7, redact=same)
        ok = data["v"] == 1 and data["session_id"] == "s1" and data["seq"] == 7
        if not ok or from_wire(json.loads(json.dumps(data))) != event:
            failures.append(event)
    assert not failures, failures
    secret = "hunter2hunter2"
    leaky: list[ev.AgentEvent] = [
        ev.ToolStarted("c1", "bash", True, "bash", {"command": f"echo {secret}", "env": {secret: [secret]}}),
        ev.ToolFinished("c1", ToolResult("ok"), Preview("diff", "edit a", f"+token = {secret}"), True),
        ev.TaskProgress("c1", ev.ToolFinished("c2", ToolResult("ok"), Preview("diff", "e", f"-{secret}"), True)),
    ]
    leaks = [e for e in leaky if secret in json.dumps(to_wire(e, session_id=None, seq=1, redact=mask))]
    assert not leaks, leaks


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


def test_host_events_round_trip() -> None:
    failures = []
    for event in HOST_EVENTS:
        data = to_wire(event, session_id="s1", seq=2, redact=same)  # ty: ignore[invalid-argument-type]
        if from_wire(json.loads(json.dumps(data))) != event:
            failures.append(event)
    assert not failures, failures
