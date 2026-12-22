"""`replay_timeline`: the whole conversation of a session file, pre-compaction messages included, `/undo` applied."""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path

from sdk.provider import Message, ToolCall

from engine.compaction import SUMMARY_PREFIX
from engine.session.paths import workspace_dir
from engine.session.recorder import FileRecorder
from engine.session.timeline import CompactionEntry, MessageEntry, ModelEntry, replay_timeline
from engine.usage import UsageRecord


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
    rec.redo([Message("user", "c")], {})  # a redo puts the undone messages back after the marker
    assert contents(replay_timeline(data_of(rec)).entries) == ["a", "b", "c"]
    rec.undo(2)
    nan = Message("assistant", "", [ToolCall("c1", "write", {"n": float("nan")})])
    rec.redo([Message("user", "d"), nan], {})  # all or none: a bad second message drops the whole record
    after = replay_timeline(data_of(rec))
    assert contents(after.entries) == ["a", "b"] and after.skipped == 1
    rec.redo([Message("user", "c")], {})
    entry = timeline.entries[2]
    assert isinstance(entry, ModelEntry) and (entry.model, entry.window) == ("fake/m1", 32768)
    assert timeline.models == ("fake/m1",)
