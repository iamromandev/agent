"""`replay_timeline`: the whole conversation of a session file, pre-compaction messages included, `/undo` applied."""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path

from sdk.provider import Image, Message, ToolCall
from src.compaction import SUMMARY_PREFIX
from src.session.paths import workspace_dir
from src.session.recorder import FileRecorder
from src.session.records import ToolMeta
from src.session.store import SessionStore
from src.session.timeline import CompactionEntry, MessageEntry, ModelEntry, replay_timeline
from src.usage import UsageRecord


def recorder(tmp_path: Path) -> tuple[FileRecorder, Path, Path]:
    root, workspace = tmp_path / "root", tmp_path / "ws"
    workspace.mkdir()
    directory = workspace_dir(root, workspace)
    directory.mkdir(parents=True)
    return FileRecorder(directory, workspace, lambda: datetime(2026, 12, 10, tzinfo=UTC)), root, workspace


def data_of(rec: FileRecorder) -> bytes:
    assert rec.path is not None
    return rec.path.read_bytes()


def contents(entries: tuple[object, ...]) -> list[str]:
    return [e.message.content for e in entries if isinstance(e, MessageEntry)]


def usage(model: str, i: int = 10, o: int = 5) -> UsageRecord:
    return UsageRecord(model, i, o, 100, False, "2026-12-10T00:00:00Z")


def test_compaction_keeps_the_messages_before_it_and_adds_a_marker(tmp_path: Path) -> None:
    # Bug caught: the timeline starts at the compaction, like `history`, and loses the first turns.
    rec, _, _ = recorder(tmp_path)
    rec.message(Message("user", "one"), None)
    rec.message(Message("assistant", "reply one"), None)
    summary = Message("user", SUMMARY_PREFIX + "they said one")
    rec.compaction([summary, Message("assistant", "reply one")], {}, 3, 12, 900, 400)
    rec.message(Message("user", "two"), None)
    timeline = replay_timeline(data_of(rec))
    kinds = [type(e).__name__ for e in timeline.entries]
    assert kinds == ["MessageEntry", "MessageEntry", "CompactionEntry", "MessageEntry"]
    assert contents(timeline.entries) == ["one", "reply one", "two"]
    marker = timeline.entries[2]
    assert isinstance(marker, CompactionEntry)
    assert (marker.pruned, marker.summarized, marker.before, marker.after) == (3, 12, 900, 400)
    assert marker.summary == "they said one"


def test_undo_removes_the_entries_of_the_undone_turn(tmp_path: Path) -> None:
    # Bug caught: an undone turn is still exported.
    rec, _, _ = recorder(tmp_path)
    rec.message(Message("user", "keep"), None)
    rec.message(Message("assistant", "ok"), None)
    rec.message(Message("user", "undone"), None)
    rec.message(Message("assistant", "gone"), None)
    rec.undo(2)
    rec.message(Message("user", "after"), None)
    timeline = replay_timeline(data_of(rec))
    assert contents(timeline.entries) == ["keep", "ok", "after"]


def test_undo_back_to_a_model_marker_keeps_the_marker(tmp_path: Path) -> None:
    # Bug caught: the marks table drops the model entry made at the cut point.
    rec, _, _ = recorder(tmp_path)
    rec.message(Message("user", "a"), None)
    rec.message(Message("assistant", "b"), None)
    rec.model("fake/m1", 32768)
    rec.message(Message("user", "c"), None)
    rec.undo(2)
    timeline = replay_timeline(data_of(rec))
    assert [type(e).__name__ for e in timeline.entries] == ["MessageEntry", "MessageEntry", "ModelEntry"]
    entry = timeline.entries[2]
    assert isinstance(entry, ModelEntry) and (entry.model, entry.window) == ("fake/m1", 32768)
    assert timeline.models == ("fake/m1",)


def test_undo_after_a_compaction_uses_the_marks_of_the_compacted_history(tmp_path: Path) -> None:
    # Bug caught: marks are not reset at a compaction, so an undo cuts at a pre-compaction index.
    rec, _, _ = recorder(tmp_path)
    rec.message(Message("user", "old"), None)
    rec.message(Message("assistant", "old reply"), None)
    rec.compaction([Message("user", SUMMARY_PREFIX + "s")], {}, 0, 2, 9, 4)
    rec.message(Message("user", "new"), None)
    rec.message(Message("assistant", "new reply"), None)
    rec.undo(1)  # back to just the summary
    timeline = replay_timeline(data_of(rec))
    assert contents(timeline.entries) == ["old", "old reply"]
    assert isinstance(timeline.entries[-1], CompactionEntry)


def test_bad_records_are_counted_and_a_cut_last_line_is_not(tmp_path: Path) -> None:
    # Bug caught: one bad record fails the export, or a half-written last line counts as damage.
    rec, _, _ = recorder(tmp_path)
    rec.message(Message("user", "fine"), None)
    path = rec.path
    assert path is not None
    with path.open("ab") as f:
        f.write(b'{"type":"message","role":"nobody","content":"x"}\n{"type":"message","role":"user","con')
    timeline = replay_timeline(path.read_bytes())
    assert contents(timeline.entries) == ["fine"]
    assert timeline.skipped == 1


def test_usage_and_models_match_what_load_reports(tmp_path: Path) -> None:
    # Bug caught: the timeline sums usage differently from /usage, or loses the model order.
    rec, root, workspace = recorder(tmp_path)
    rec.message(Message("user", "hi"), None)
    rec.message(Message("assistant", "yo"), None)
    rec.usage(usage("a"))
    rec.usage(usage("b", 3, 4))
    rec.usage(usage("a"))
    data = data_of(rec)
    timeline = replay_timeline(data)
    loaded = SessionStore(root, workspace).load(rec.session_id)
    assert timeline.usage == loaded.usage
    assert timeline.models == ("a", "b")


def test_post_undo_messages_equal_the_stores_history_without_compaction(tmp_path: Path) -> None:
    # Bug caught: the two replays drift apart on tool results, images and undo.
    rec, root, workspace = recorder(tmp_path)
    call = ToolCall("c1", "read", {"path": "a.py"})
    rec.message(Message("user", "q", images=(Image("png", b"\x89PNG", "a.png"),)), None)
    rec.message(Message("assistant", "", tool_calls=[call]), None)
    rec.message(Message("tool", "body", tool_call_id="c1", name="read"), ToolMeta("read a.py", "1 line"))
    rec.message(Message("user", "dropped"), None)
    rec.undo(3)
    data = data_of(rec)
    timeline = replay_timeline(data)
    loaded = SessionStore(root, workspace).load(rec.session_id)
    assert [e.message for e in timeline.entries if isinstance(e, MessageEntry)] == loaded.history
    tool_entry = timeline.entries[2]
    assert isinstance(tool_entry, MessageEntry) and tool_entry.meta == ToolMeta("read a.py", "1 line")


def _assistant_line(arguments: str) -> bytes:
    return (
        '{"type":"message","role":"assistant","content":"","tool_calls":[{"id":"c","name":"x","arguments":'
        + arguments
        + "}]}\n"
    ).encode()


def test_arguments_nested_too_deep_or_not_finite_make_a_bad_record(tmp_path: Path) -> None:
    # Bug caught: 1500-deep arguments (or NaN) enter the timeline and later crash or poison the JSON export.
    rec, _, _ = recorder(tmp_path)
    rec.message(Message("user", "q"), None)
    data = data_of(rec)
    deep = '{"a":' + "[" * 200 + "1" + "]" * 200 + "}"
    ok = '{"a":' + "[" * 30 + "1" + "]" * 30 + "}"
    for bad in (deep, '{"a":NaN}', '{"a":[Infinity]}', '{"a":-Infinity}'):
        timeline = replay_timeline(data + _assistant_line(bad))
        assert timeline.skipped == 1 and len(timeline.entries) == 1, bad
    timeline = replay_timeline(data + _assistant_line(ok))
    assert timeline.skipped == 0 and len(timeline.entries) == 2
