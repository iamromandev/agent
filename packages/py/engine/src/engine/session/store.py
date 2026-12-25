"""Listing and loading saved sessions for one workspace.

Listing reads each file once and counts message lines by substring instead of parsing
them (NFR2). That is exact because records are written with a fixed key order and JSON
escapes newlines, so `\\n{"type":"message","role":"user"` can only be the start of a record.
"""

from __future__ import annotations

import builtins
import contextlib
import json
import os
import re
import stat
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

from sdk.images import describe
from sdk.provider import Message
from sdk.text import escape_display

from engine.session.paths import workspace_dir
from engine.session.records import (
    FORMAT_VERSION,
    RecordError,
    SessionHeader,
    ToolMeta,
    compaction_notice,
    dumps,
    fork_title,
    message_from_obj,
    model_notice,
)
from engine.session.timeline import Timeline, replay_timeline
from engine.session.ulid import new_ulid
from engine.todo import TodoItem, current_todos
from engine.usage import UsageAccumulator, UsageTotals, usage_from_obj

MIN_PREFIX = 6
UNTITLED = "(untitled)"
_SAFE_ID = re.compile(r"[A-Za-z0-9_-]+")
_TITLE_MARK = b'\n{"type":"title"'
_COUNTED_MARKS = (b'\n{"type":"message","role":"user"', b'\n{"type":"message","role":"assistant"')


@dataclass(frozen=True)
class SessionInfo:
    id: str
    path: Path
    title: str  # "(untitled)" if no title record
    created_at: datetime
    updated_at: datetime  # file mtime (about the last record), timezone-aware
    message_count: int  # user + assistant message records
    open_elsewhere: bool = False  # another agent process has it open (its session lock is held)
    live: bool = False  # open in the daemon a `--shared` client asked: opening it shares it


@dataclass(frozen=True)
class TranscriptItem:
    kind: Literal["user", "assistant", "tool", "notice"]
    text: str  # user text / assistant markdown / tool label / notice text
    summary: str = ""  # tool result summary


@dataclass(frozen=True)
class LoadedSession:
    info: SessionInfo
    history: list[Message]
    tool_meta: dict[str, ToolMeta]  # by tool_call_id
    items: list[TranscriptItem]
    skipped_lines: int  # complete-but-invalid lines skipped (a cut last line is not counted)
    todos: tuple[TodoItem, ...] = ()  # the todo list as the last successful `todo` call left it
    usage: UsageTotals = field(default_factory=UsageTotals)  # the sum of the file's usage records (never cut by an undo or a compaction)
    unrecorded: bool = False  # the file has messages but was not started by a version that records usage
    # Each message's own meta, parallel to `history`: a provider may repeat a call id, so `tool_meta` can't tell them apart.
    metas: list[ToolMeta | None] = field(default_factory=list)


class SessionError(Exception):
    """A user-facing message about a session that can't be used."""


class SessionNotFound(SessionError): ...


class AmbiguousSession(SessionError): ...


class SessionStore:
    def __init__(self, root: Path, workspace: Path) -> None:
        self._workspace = workspace.resolve()
        self._directory = workspace_dir(root, workspace)
        self._skipped: list[Path] = []

    @property
    def skipped(self) -> builtins.list[Path]:
        """Files the last `list()` left out because they could not be used."""
        return list(self._skipped)

    def list(self) -> builtins.list[SessionInfo]:  # `list` is shadowed by this method in the class body
        """This workspace's sessions, most recently updated first."""
        infos: list[SessionInfo] = []
        skipped: list[Path] = []
        try:
            # Real folders are not sessions and are ignored. Symlinks and special files are reported by _read.
            paths = sorted(p for p in self._directory.glob("*.jsonl") if p.is_symlink() or not p.is_dir())
        except OSError:
            paths = []
        for path in paths:
            try:
                header, data, mtime = self._read(path)
                infos.append(self._info(path, header, data, mtime))
            except (SessionError, OSError):
                skipped.append(path)
        self._skipped = skipped
        return sorted(infos, key=lambda i: (i.updated_at, i.id), reverse=True)

    def latest(self) -> SessionInfo | None:
        infos = self.list()
        return infos[0] if infos else None

    def find(self, prefix: str) -> SessionInfo:
        if len(prefix) < MIN_PREFIX:
            raise SessionNotFound(f'Session id "{prefix}" is too short: give at least {MIN_PREFIX} characters')
        wanted = prefix.upper()
        matches = [info for info in self.list() if info.id.upper().startswith(wanted)]
        if not matches:
            raise SessionNotFound(f'No saved session "{prefix}" for this folder')
        if len(matches) > 1:
            raise AmbiguousSession(f'Session id "{prefix}" matches {len(matches)} sessions: give more characters')
        return matches[0]

    def load(self, session_id: str) -> LoadedSession:
        info, header, data = self._open_session(session_id)
        return self._replay(info, data, header.tracks_usage)

    def timeline(self, session_id: str) -> tuple[SessionInfo, Timeline, bool]:
        """The session's whole conversation for an export (see `replay_timeline`), with its info and whether some of
        it has no usage records. Reads the file only; fails like `load`."""
        info, header, data = self._open_session(session_id)
        timeline = replay_timeline(data)
        return info, timeline, info.message_count > 0 and not header.tracks_usage

    def _open_session(self, session_id: str) -> tuple[SessionInfo, SessionHeader, bytes]:
        if not _SAFE_ID.fullmatch(session_id):
            raise SessionNotFound(f'No saved session "{session_id}" for this folder')
        path = self._directory / f"{session_id}.jsonl"
        try:
            header, data, mtime = self._read(path)
        except FileNotFoundError as error:
            raise SessionNotFound(f'No saved session "{session_id}" for this folder') from error
        except OSError as error:
            raise SessionError(f"Could not read session {session_id}: {error.strerror or error}") from error
        return self._info(path, header, data, mtime), header, data

    def fork(self, session_id: str) -> SessionInfo | None:
        """A new session that holds a copy of every complete record of `session_id`, under a new id, titled like the
        original with a fork suffix. None when the original has no saved message (nothing is written then).

        The copy is written under a temporary name that is not a session file, then linked into place under its
        own name (a link, so a name that already exists is never replaced), so a failure leaves no session behind.
        The original is only read. Raises SessionNotFound, or SessionError when the original cannot be read or the
        copy cannot be written or read back.
        """
        if not _SAFE_ID.fullmatch(session_id):
            raise SessionNotFound(f'No saved session "{session_id}" for this folder')
        path = self._directory / f"{session_id}.jsonl"
        try:
            header, data, mtime = self._read(path)
        except FileNotFoundError as error:
            raise SessionNotFound(f'No saved session "{session_id}" for this folder') from error
        except OSError as error:
            raise SessionError(f"Could not read session {session_id}: {error.strerror or error}") from error
        info = self._info(path, header, data, mtime)
        if info.message_count == 0:
            return None

        new_id = new_ulid()
        stamp = datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")
        head_end = data.find(b"\n")
        body = data[head_end + 1 : data.rfind(b"\n") + 1]  # the complete records after the header, as they are
        new_header = SessionHeader(new_id, header.workspace, stamp, tracks_usage=header.tracks_usage)
        content = (dumps(new_header.to_obj()) + "\n").encode() + body
        if info.title != UNTITLED:
            title = {"type": "title", "title": fork_title(info.title), "at": stamp}
            content += (dumps(title) + "\n").encode()
        final = self._directory / f"{new_id}.jsonl"
        temporary = self._directory / f".{new_id}.forking"
        created = linked = False
        try:
            from engine.session.recorder import _secure_dir  # local: the recorder imports this module's SessionError

            _secure_dir(self._directory, create=False)  # a folder swapped for a link since the recorder opened it
            _write_new_file(temporary, content)
            created = True
            os.link(temporary, final)
            linked = True
            os.unlink(temporary)
            created = False
        except OSError as error:
            if linked:
                with contextlib.suppress(OSError):
                    os.unlink(final)
            if created:  # only a temporary this call made: _write_new_file cleans up its own partial file
                with contextlib.suppress(OSError):
                    os.unlink(temporary)
            raise SessionError(f"the new session could not be written: {error.strerror or error}") from error
        try:
            header, data, mtime = self._read(final)
            return self._info(final, header, data, mtime)
        except (SessionError, OSError) as error:
            with contextlib.suppress(OSError):
                os.unlink(final)
            raise SessionError(f"the new session could not be read back: {error}") from error

    def discard(self, info: SessionInfo) -> None:
        """Remove the session file `info` names, when it is one of this store's sessions (a fork that was written
        but could not be taken over). Never raises: the file being gone is the usual case."""
        if not _SAFE_ID.fullmatch(info.id):
            return
        with contextlib.suppress(OSError):
            (self._directory / f"{info.id}.jsonl").unlink()

    def _read(self, path: Path) -> tuple[SessionHeader, bytes, float]:
        """Read a file and check its header. Raises SessionError when it can't be used.

        The file is opened without following a symlink, and must be a regular file: a FIFO would block
        the read, and a link could point outside the sessions folder.
        """
        name = path.stem
        if not _SAFE_ID.fullmatch(name):
            raise SessionError(f"Session file {path.name} does not have a valid session id as its name")
        data, mtime = _read_regular_file(path)
        end = data.find(b"\n")
        if end < 0:
            raise SessionError(f"Session {name} has an unreadable header")
        try:
            header = SessionHeader.from_obj(json.loads(data[:end]))
            _parse_time(header.created_at)
        except (ValueError, RecursionError) as error:  # json errors, bad UTF-8, RecordError, a bad date, deep nesting
            raise SessionError(f"Session {name} has an unreadable header") from error
        if header.version != FORMAT_VERSION:
            raise SessionError(
                f"Session {name} uses format version {header.version}, which this agent does not understand"
            )
        if header.id != name:  # a copied or renamed file: the file name is the id that load() can find
            raise SessionError(f"Session {name} was copied or renamed: its header says {header.id}")
        if header.workspace != str(self._workspace):
            raise SessionError(f"Session {name} belongs to a different workspace")
        return header, data, mtime

    def _info(self, path: Path, header: SessionHeader, data: bytes, mtime: float) -> SessionInfo:
        from engine.session.lock import SessionLock  # the lock module builds on this one's SessionError

        complete = data[: data.rfind(b"\n") + 1]  # a cut last line is not a record yet
        created_at = _parse_time(header.created_at)
        return SessionInfo(
            id=path.stem,
            path=path,
            title=_last_title(complete),
            created_at=created_at,
            updated_at=_updated_at(mtime, created_at),
            message_count=sum(complete.count(mark) for mark in _COUNTED_MARKS),
            open_elsewhere=SessionLock.held_elsewhere(path.parent, path.stem),
        )

    def _replay(self, info: SessionInfo, data: bytes, tracks_usage: bool) -> LoadedSession:
        complete = data[: data.rfind(b"\n")]  # drops a cut last line, if there is one
        history: list[Message] = []
        tool_meta: dict[str, ToolMeta] = {}
        items: list[TranscriptItem] = []
        metas: list[ToolMeta | None] = []  # parallel to `history`
        undone: list[tuple[list[Message], list[ToolMeta | None]]] = []  # what each undo cut, for its redo
        marks: dict[int, int] = {0: 0}  # history length -> items length at that point (where an undo can cut)
        base: tuple[TodoItem, ...] = ()  # the list a compaction record carried over
        usage = UsageAccumulator()
        any_message = False
        skipped = 0
        for line in complete.split(b"\n")[1:]:  # the first line is the header
            if not line.strip():
                continue
            try:
                obj = json.loads(line)
                kind = obj.get("type") if isinstance(obj, dict) else None
                if kind == "message":
                    message, meta = message_from_obj(obj)
                    any_message = True
                    undone.clear()
                    history.append(message)
                    metas.append(meta)
                    _remember(tool_meta, message, meta)
                    items.extend(_items(message, meta))
                    marks[len(history)] = len(items)
                elif kind == "compaction":
                    base = current_todos(history, base)
                    history, metas, notice = _compaction(obj, tool_meta, history, metas)
                    items.append(notice)
                    marks = {len(history): len(items)}
                elif kind == "model":
                    name, window = obj.get("model"), _size(obj.get("window"))
                    if not isinstance(name, str) or window is None:
                        raise RecordError("bad model record")
                    items.append(TranscriptItem("notice", model_notice(name, window)))
                    marks[len(history)] = len(items)  # an undo back to here keeps the notice
                elif kind == "usage":
                    usage.add(usage_from_obj(obj))
                elif kind == "undo":
                    keep = _size(obj.get("keep"))
                    if keep is None or keep not in marks:
                        raise RecordError("bad undo record")
                    cut = {m.tool_call_id for m in history[keep:] if m.tool_call_id}
                    undone.append((history[keep:], metas[keep:]))
                    del history[keep:]
                    del metas[keep:]
                    kept = {m.tool_call_id for m in history if m.tool_call_id}
                    for call_id in cut - kept:
                        tool_meta.pop(call_id, None)
                    del items[marks[keep] :]
                    marks = {length: size for length, size in marks.items() if length <= keep}
                elif kind == "redo":
                    raw = obj.get("messages")
                    if not isinstance(raw, list):
                        raise RecordError("bad redo record")
                    parsed = [message_from_obj(entry, embedded=True) for entry in raw]  # all or none
                    cut_messages, cut_metas = undone.pop() if undone else ([], [])
                    # The record's own meta was looked up by call id: what the undo cut is exact.
                    same = [(m.role, m.tool_call_id) for m, _ in parsed] == [(m.role, m.tool_call_id) for m in cut_messages]
                    metas.extend(cut_metas if same else [meta for _, meta in parsed])
                    for message, meta in parsed:
                        history.append(message)
                        _remember(tool_meta, message, meta)
                        items.extend(_items(message, meta))
                        marks[len(history)] = len(items)
                elif kind is None:
                    raise RecordError("record without a type")
            except (ValueError, TypeError, AttributeError, RecursionError):  # bad JSON or UTF-8, RecordError
                skipped += 1
        return LoadedSession(info, history, tool_meta, items, skipped, current_todos(history, base), usage.totals(), any_message and not tracks_usage, metas)


def _write_new_file(path: Path, content: bytes) -> None:
    """Create `path` (never over an existing file, never through a symlink) with mode 0600 and write all of `content`.
    A file this call created is removed again when the write fails."""
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW | os.O_CLOEXEC, 0o600)
    try:
        os.fchmod(fd, 0o600)  # whatever the umask
        view = memoryview(content)
        while view:
            written = os.write(fd, view)
            if written == 0:
                raise OSError("the file accepted no bytes")
            view = view[written:]
    except BaseException:
        with contextlib.suppress(OSError):
            os.close(fd)
        with contextlib.suppress(OSError):
            os.unlink(path)
        raise
    try:
        os.close(fd)
    except BaseException:
        with contextlib.suppress(OSError):
            os.unlink(path)
        raise


def _read_regular_file(path: Path) -> tuple[bytes, float]:
    """The bytes and mtime of a regular file, opened with `O_NOFOLLOW` (and `O_NONBLOCK`, so a FIFO can't hang us)."""
    fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK | os.O_CLOEXEC)
    try:
        info = os.fstat(fd)
        if not stat.S_ISREG(info.st_mode):
            raise SessionError(f"Session file {path.name} is not a regular file")
        with os.fdopen(fd, "rb", closefd=False) as file:
            return file.read(), info.st_mtime
    finally:
        os.close(fd)


def _parse_time(text: str) -> datetime:
    moment = datetime.fromisoformat(text)
    return moment if moment.tzinfo else moment.replace(tzinfo=UTC)


def _updated_at(mtime: float, fallback: datetime) -> datetime:
    """The file's mtime as a date, or `fallback` when the mtime is not one (a clock or filesystem gone wrong)."""
    try:
        return datetime.fromtimestamp(mtime, UTC)
    except (OverflowError, ValueError, OSError):
        return fallback


def _last_title(complete: bytes) -> str:
    end = len(complete)
    while (start := complete.rfind(_TITLE_MARK, 0, end)) >= 0:
        line_end = complete.find(b"\n", start + 1)
        try:
            title = json.loads(complete[start + 1 : line_end])["title"]
            if isinstance(title, str):
                return title
        except (ValueError, KeyError, TypeError, RecursionError):
            pass
        end = start
    return UNTITLED


def _remember(tool_meta: dict[str, ToolMeta], message: Message, meta: ToolMeta | None) -> None:
    if meta and message.tool_call_id:
        tool_meta[message.tool_call_id] = meta


def _items(message: Message, meta: ToolMeta | None) -> builtins.list[TranscriptItem]:
    """The transcript entries for a message: its own, then one notice line per image it carries."""
    own = transcript_item(message, meta)
    lines = [TranscriptItem("notice", f"image {escape_display(i.name)} ({describe(i)})") for i in message.images]
    return [own, *lines] if own is not None else lines


message_items = _items  # the transcript entries of a message: what replay shows for it, also for a redone turn


def transcript_item(message: Message, meta: ToolMeta | None) -> TranscriptItem | None:
    """The transcript entry for a message. An assistant turn that only calls tools has none."""
    if message.role == "tool":
        return TranscriptItem("tool", meta.label if meta else message.name or "", meta.summary if meta else "")
    if message.role == "assistant" and not message.content:
        return None
    return TranscriptItem("user" if message.role == "user" else "assistant", message.content)


def _size(value: object) -> int | None:
    return value if isinstance(value, int) and not isinstance(value, bool) else None


def _compaction(
    obj: dict[str, Any], tool_meta: dict[str, ToolMeta], old: list[Message], old_metas: list[ToolMeta | None]
) -> tuple[list[Message], list[ToolMeta | None], TranscriptItem]:
    raw, pruned, summarized = obj.get("history"), _size(obj.get("pruned")), _size(obj.get("summarized"))
    if not isinstance(raw, list) or pruned is None or summarized is None:
        raise RecordError("bad compaction record")
    parsed = [message_from_obj(entry, embedded=True) for entry in raw]
    for message, meta in parsed:
        _remember(tool_meta, message, meta)
    notice = compaction_notice(pruned, summarized, _size(obj.get("before")), _size(obj.get("after")))
    history = [message for message, _ in parsed]
    metas = [meta for _, meta in parsed]
    # The record's metas were looked up by call id. It keeps the newest results, so pair them from the end with the old ones.
    at = len(old)
    for index in range(len(history) - 1, -1, -1):
        message = history[index]
        if message.role != "tool":
            continue
        for before in range(at - 1, -1, -1):
            if (old[before].role, old[before].tool_call_id, old[before].name) == ("tool", message.tool_call_id, message.name):
                metas[index], at = old_metas[before] or metas[index], before
                break
    return history, metas, TranscriptItem("notice", notice)
