"""What the user's working files hold that the last commit does not: the file list, and one file's diff on demand.

UI-free. This reads the user's own repository, so it follows two rules: it never runs a program the repository names
(filters, hooks, a file-system monitor, external diffs), and it never writes there or contacts a network. `git diff`,
`git status`, `git ls-files -m` and `git diff-files` run the repository's filters, so none of them is used: git only
lists its index, the last commit and the untracked files, and Python compares them with the files on disk. The shadow
repository of the checkpoints is not involved.

A protected file, or one that git changes through a filter, is judged by its size and time and never opened. Comparing
contents has a time limit; a file it does not reach is only counted (`Uncommitted.unchecked`)."""

from __future__ import annotations

import asyncio
import hashlib
import os
import re
import stat
import threading
from collections.abc import Collection, Coroutine, Iterator, Mapping, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Literal, NamedTuple, NoReturn

from sdk.guardrails.paths import ProtectedPaths, fd_path
from sdk.programs import find_git, isolated_git_env, read_nofollow
from sdk.text import escape_display

from engine.checkpoints.git import GIT_TIMEOUT, GitError, GitTimeout, run_process
from engine.checkpoints.store import BLOB_LIMIT, DiffEntry, parse_diff
from engine.turn_diff import (
    DIFF_BYTES,
    DIFF_SECONDS,
    FILE_LIST_LIMIT,
    LIST_SECONDS,
    SYMLINK,
    TOO_BIG,
    Budget,
    ChangeSet,
    DiffItem,
    FileDiff,
    TooLarge,
    compare,
    count_lines,
    in_thread,
    make_item,
)

NO_REPOSITORY = "Uncommitted changes need a git repository"
UNREADABLE = "git could not read this repository"
PROTECTED = "protected"
NOT_COMPARED = "uses a git filter: not compared"
UNAVAILABLE = "unavailable"
REASON_CHARS = 200
SUBMODULE = 0o160000
CHUNK = 1 << 20
CHECK_SECONDS = 10.0  # comparing contents; counting lines has `LIST_SECONDS` of its own
SECOND = 1_000_000_000  # nanoseconds
ON_DISK = "0" * 40  # as in git's raw format: the content's id is not known, look at the file

OPTIONS = ("-c", "core.fsmonitor=false", "-c", "core.untrackedCache=false", "-c", "core.quotePath=false")
CONFIG_KEYS = r"^core\.(excludesfile|autocrlf|filemode)$"

# When git turns CRLF into LF for a commit: for every content of the file, or only for one it takes for text.
Conversion = Literal["always", "auto"]


class NotAvailable(Exception):
    """There is nothing to compare with; the text is the one line the viewer shows."""


@dataclass(frozen=True)
class RepoGit:
    """Read-only git in the user's repository, with the settings the comparison needs."""

    program: str
    workspace: Path
    index: Path
    excludes: str | None = None  # the user's own ignore file, when the repository names none
    autocrlf: bool = False
    file_mode: bool = True

    async def run(self, *args: str, stdin: bytes | None = None) -> bytes:
        options = ("-c", f"core.excludesFile={self.excludes}") if self.excludes else ()
        return await _git(self.program, self.workspace, _env(), *options, *args, stdin=stdin, what=args[0])


@dataclass(frozen=True)
class Uncommitted(ChangeSet):
    repo: RepoGit
    workspace: Path
    converted: Mapping[str, Conversion]  # the paths whose line endings git converts
    unchecked: int = 0  # files that time did not allow to compare: they are not in the list, nor in `more`


class Entry(NamedTuple):
    """One line of git's index. `mtime` and `ctime` (seconds, nanoseconds) and `size` are the file's when git last looked
    at it, None when git did not say."""

    path: str
    tag: str
    mode: int
    sha: str
    stage: int
    mtime: tuple[int, int] | None
    size: int | None
    ctime: tuple[int, int] | None


# running git


def _env() -> dict[str, str]:
    """No user or system config, and no way to fetch content a partial clone lacks: an empty protocol list stops old git,
    `GIT_NO_LAZY_FETCH` makes new git answer `missing`. Content is what its id says, whatever `git replace` puts in its
    place. `LC_ALL`: the messages are looked at."""
    own = {"GIT_ALLOW_PROTOCOL": "", "GIT_NO_LAZY_FETCH": "1", "GIT_NO_REPLACE_OBJECTS": "1", "LC_ALL": "C"}
    return {**isolated_git_env(), **own}


def _user_env() -> dict[str, str]:
    """The environment for reading the user's own git config."""
    return {**{k: v for k, v in os.environ.items() if not k.upper().startswith("GIT_")}, "LC_ALL": "C"}


async def _git(
    program: str, workspace: Path, env: Mapping[str, str], *args: str, stdin: bytes | None = None, what: str
) -> bytes:
    argv = [program, *OPTIONS, *args]
    return await run_process(argv, env=env, cwd=workspace, stdin=stdin, timeout=GIT_TIMEOUT, what=f"git {what}")


async def _together[T](*calls: Coroutine[Any, Any, T]) -> list[T]:
    """All results in order; the first failure stops the other calls and is raised as itself."""
    try:
        async with asyncio.TaskGroup() as group:
            tasks = [group.create_task(call) for call in calls]
    except* (GitError, OSError) as failed:
        first: BaseException = failed
        while isinstance(first, BaseExceptionGroup):
            first = first.exceptions[0]
        _raise(first)
    return [task.result() for task in tasks]


def _raise(error: BaseException) -> NoReturn:
    raise error


def _parse_config(raw: bytes) -> dict[str, str]:
    """`git config -z --get-regexp`: `<key>\\n<value>\\0`, or `<key>\\0` for a key without a value (true)."""
    found: dict[str, str] = {}
    for record in raw.split(b"\0"):
        if record:
            key, given, value = os.fsdecode(record).partition("\n")
            found[key.lower()] = value if given else "true"  # the last one wins, as in git
    return found


async def _config(program: str, workspace: Path, env: Mapping[str, str], *scope: str) -> dict[str, str]:
    try:
        raw = await _git(program, workspace, env, "config", *scope, "-z", "--get-regexp", CONFIG_KEYS, what="config")
    except GitTimeout:
        raise
    except GitError:  # exit 1: none of them is set, or there is no such file
        return {}
    return _parse_config(raw)


def _user_config_files() -> list[str]:
    """The user's own git config files, in the order git reads them: the later one wins. (`git config --global` reads
    only one of the two.)"""
    folder = os.environ.get("XDG_CONFIG_HOME") or os.path.expanduser("~/.config")
    return [f"{folder}/git/config", os.path.expanduser("~/.gitconfig")]


def _split_index(index: Path) -> bool:
    """Is the index split in two files? git then sets the time of the shared one whenever it reads the index, so
    reading such a repository would write to it."""
    shared = [p.name.partition(".")[2] for p in index.parent.glob("sharedindex.*")]
    if not shared:
        return False
    data = read_nofollow(index)
    return any(re.fullmatch("(?:[0-9a-f]{2})+", name) and bytes.fromhex(name) in data for name in shared)


def _line(answer: bytes) -> str:
    return os.fsdecode(answer.removesuffix(b"\n"))


async def _open(workspace: Path) -> RepoGit:
    env = _env()
    program = await asyncio.to_thread(find_git, env, workspace)
    if program is None:
        raise NotAvailable(NO_REPOSITORY)
    top, prefix, index_path = await _together(  # one answer each: a folder's name may hold a newline
        *(
            _git(program, workspace, env, "rev-parse", *asked, what="rev-parse")
            for asked in (("--show-toplevel",), ("--show-prefix",), ("--git-path", "index"))
        )
    )
    folder = os.path.join(_line(top), _line(prefix))
    if not os.path.samefile(folder, workspace):  # `core.worktree`
        raise GitError("its files are in another folder")
    index = workspace / _line(index_path)
    if await asyncio.to_thread(_split_index, index):
        raise GitError("it uses a split index, which git changes when it reads it")
    own, *files = await _together(
        _config(program, workspace, env),
        *(_config(program, workspace, _user_env(), "--file", name, "--includes") for name in _user_config_files()),
    )
    user = {key: value for file in files for key, value in file.items()}
    merged = {**user, **own}
    excludes = user.get("core.excludesfile") if "core.excludesfile" not in own else None
    return RepoGit(
        program,
        workspace,
        index,
        os.path.expanduser(excludes) if excludes else None,
        merged.get("core.autocrlf", "").lower() in ("true", "yes", "on", "1", "input"),
        merged.get("core.filemode", "true").lower() not in ("false", "no", "off", "0", ""),
    )


# what git lists

_ENTRY = re.compile(rb"([A-Za-z?]) ([0-7]{6}) ([0-9a-f]{64}|[0-9a-f]{40}) ([0-3])\t([^\0]+)\0")
_STAT = re.compile(rb"  ctime: (\d+):(\d+)\n  mtime: (\d+):(\d+)\n(?:  [^\n]*\n)*?  size: (\d+)\t")


def parse_index(raw: bytes) -> list[Entry]:
    """`ls-files -s -v --debug -z`: after each path's NUL come indented lines with what git knows of the file. Their
    format may change: without them the file's size and time are unknown."""
    entries: list[Entry] = []
    found = _ENTRY.search(raw)
    if raw and found is None:
        raise GitError("unexpected ls-files output")
    while found is not None:
        following = _ENTRY.search(raw, found.end())
        stat_lines = _STAT.match(raw, found.end(), following.start() if following else len(raw))
        tag, mode, sha, stage, path = found.groups()
        entries.append(
            Entry(
                os.fsdecode(path),
                tag.decode(),
                int(mode, 8),
                sha.decode(),
                int(stage),
                (int(stat_lines[3]), int(stat_lines[4])) if stat_lines else None,
                int(stat_lines[5]) if stat_lines else None,
                (int(stat_lines[1]), int(stat_lines[2])) if stat_lines else None,
            )
        )
        found = following
    return entries


# the list


def _why(error: Exception) -> str:
    text = str(error)
    if "not a git repository" in text:
        return NO_REPOSITORY
    first = (text.splitlines() or [""])[0]
    return f"{UNREADABLE}: {escape_display(first[:REASON_CHARS])}"


async def read_uncommitted(workspace: Path, paths: ProtectedPaths) -> Uncommitted:
    """The files in `workspace` that differ from the last commit, whatever is staged. Raises NotAvailable."""
    try:
        return await _read(workspace, paths)
    except (GitError, OSError) as error:
        raise NotAvailable(_why(error)) from error


async def _read(workspace: Path, paths: ProtectedPaths) -> Uncommitted:
    repo = await _open(workspace)
    index_time = await asyncio.to_thread(_mtime, repo.index)  # before the listing: a later write only means more hashing
    committed = await _has_commit(repo)
    listed, staged, new = await _together(
        repo.run("ls-files", "-s", "-v", "--debug", "-z"),
        repo.run(
            "diff-index", "--cached", "--raw", "-z", "--no-abbrev", "--no-renames", "--ignore-submodules", "--relative",
            "HEAD", "--", ".",
        ) if committed else _nothing(),
        repo.run("ls-files", "-o", "--exclude-standard", "-z"),
    )  # fmt: skip
    # Reading the facts of every file has no deadline, only the caller's cancel.
    candidates = await in_thread(
        lambda budget: _candidates(repo, listed, staged if committed else None, new, index_time, paths, budget),
        Budget(threading.Event(), LIST_SECONDS),
    )
    open_ones = [c for c in candidates if not c.protected]  # their content may be read
    attributes = await _attributes(repo, [c.path for c in open_ones if c.regular])
    sizes = await _sizes(repo, {c.old.sha for c in open_ones if c.old is not None and not c.same_size})
    changes, more, unchecked = await in_thread(
        lambda budget: _confirm(repo, candidates, attributes, sizes, paths, budget),
        Budget(threading.Event(), CHECK_SECONDS),
    )
    sizes |= await _sizes(repo, {c.entry.old_sha for c in changes if c.countable and c.entry.old_sha} - sizes.keys())
    changes = [replace(c, old_size=sizes.get(c.entry.old_sha or "")) for c in changes]
    budget = Budget(threading.Event(), LIST_SECONDS)
    wanted = [
        c.entry.old_sha
        for c in changes
        if c.countable and c.entry.old_sha and max(c.old_size or 0, c.new_size or 0) <= DIFF_BYTES
    ]
    blobs = {} if budget.expired() else await _blobs(repo, wanted, sizes)
    items = await in_thread(lambda b: _items(repo, changes, blobs, paths, b), budget)
    converted = {c.entry.path: c.convert for c in changes if c.convert is not None}
    return Uncommitted(tuple(items), more, False, repo, workspace, converted, unchecked)


async def _nothing() -> bytes:
    return b""


def _mtime(path: Path) -> int | None:
    try:
        return os.lstat(path).st_mtime_ns
    except OSError:
        return None  # nothing was ever staged


async def _has_commit(repo: RepoGit) -> bool:
    """False only on a branch that does not exist yet. A HEAD that cannot be resolved for another reason is a GitError:
    every file would be listed as new."""
    try:
        await repo.run("rev-parse", "-q", "--verify", "HEAD")
        return True
    except GitError as error:
        if error.code != 1:
            raise
    try:
        await repo.run("symbolic-ref", "-q", "HEAD")  # names a branch that does not exist, fails on one it cannot read
        return False
    except GitTimeout:
        raise
    except GitError as error:
        raise GitError("its HEAD or its current branch is broken") from error


# what each file on disk is


class Side(NamedTuple):
    mode: int
    sha: str


class Seen(NamedTuple):
    """A regular file or a link as `lstat` sees it, with git's mode for it."""

    mode: int
    size: int


@dataclass(frozen=True)
class Candidate:
    """A file that may differ from the last commit: nothing of it was read yet."""

    path: str
    old: Side | None  # in the last commit
    seen: Seen | None  # on disk
    staged: str | None  # the id of the plain index entry
    same_size: bool  # the index already says that its size is the committed one: only its content can tell
    same_stat: bool  # its size and time are the ones git recorded
    clean: bool  # so is its ctime, and it is older than the index: its content is `staged`
    protected: bool

    @property
    def regular(self) -> bool:
        """Is there a regular file to compare (attributes don't apply to links)?"""
        side = self.seen or self.old
        return side is not None and stat.S_ISREG(side.mode)

    def changed_by_facts(self) -> bool:
        """Whether it changed, for a file whose content must not be read."""
        if self.old is None or self.seen is None or not self.same_stat:
            return True
        return self.staged != self.old.sha or self.seen.mode != self.old.mode


def _git_mode(mode: int) -> int:
    """The mode git keeps for a file: only the owner's execute bit counts."""
    return SYMLINK if stat.S_ISLNK(mode) else 0o100755 if mode & 0o100 else 0o100644


def _look(root: str, path: str, folders: dict[str, bool]) -> os.stat_result | None:
    """`lstat` of a regular file or link; None when there is none, or when a folder above it is a link."""
    if not _real_folder(root, path.rpartition("/")[0], folders):
        return None
    try:
        info = os.lstat(f"{root}/{path}")
    except (OSError, ValueError):
        return None
    return info if stat.S_ISREG(info.st_mode) or stat.S_ISLNK(info.st_mode) else None


def _real_folder(root: str, folder: str, known: dict[str, bool]) -> bool:
    if not folder:
        return True
    if (answer := known.get(folder)) is None:
        try:
            is_folder = stat.S_ISDIR(os.lstat(f"{root}/{folder}").st_mode)
        except OSError:
            is_folder = False
        answer = known[folder] = is_folder and _real_folder(root, folder.rpartition("/")[0], known)
    return answer


def _seen(repo: RepoGit, info: os.stat_result | None, known_mode: int | None) -> Seen | None:
    """`known_mode`: git's own mode of the file, kept when the repository says that modes on disk mean nothing."""
    if info is None:
        return None
    mode = _git_mode(info.st_mode)
    if not repo.file_mode and known_mode is not None and stat.S_ISREG(mode) and stat.S_ISREG(known_mode):
        mode = known_mode
    return Seen(mode, info.st_size)


def _same_time(known: tuple[int, int], found: int) -> bool:
    """`found` in nanoseconds; a git or a file system without the finer part keeps whole seconds."""
    seconds, nanoseconds = known
    return found == seconds * SECOND + nanoseconds if nanoseconds else found // SECOND == seconds


def _before(known: tuple[int, int], index_time: int) -> bool:
    seconds, nanoseconds = known
    return seconds * SECOND + nanoseconds < index_time if nanoseconds else seconds < index_time // SECOND


def _stat_matches(entry: Entry, info: os.stat_result, index_time: int | None) -> tuple[bool, bool]:
    """Are size and time those of the index, and is the file certainly the one git read: its ctime, which nobody can set
    back, is the same too, and both times are before the index was written?"""
    if entry.mtime is None or entry.size is None or entry.size != info.st_size & 0xFFFFFFFF:
        return False, False
    if not _same_time(entry.mtime, info.st_mtime_ns):
        return False, False
    if entry.ctime is None or index_time is None or not _same_time(entry.ctime, info.st_ctime_ns):
        return True, False
    return True, _before(entry.mtime, index_time) and _before(entry.ctime, index_time)


# An empty, `.` or `..` part, also the empty first one of an absolute path.
_OUTSIDE = re.compile(r"(?:^|/)\.{0,2}(?:/|\Z)")


def _check_paths(names: Collection[str]) -> None:
    """git never writes such an index, but one that was made by hand could name any file on the disk."""
    if any(_OUTSIDE.search(name) for name in names):
        raise GitError("it names a file outside its folder")


def _candidates(
    repo: RepoGit,
    listed: bytes,
    staged: bytes | None,
    new: bytes,
    index_time: int | None,
    paths: ProtectedPaths,
    budget: Budget,
) -> list[Candidate]:
    """Every file that size, time, mode and ids don't already prove to be the committed one, sorted by path. `staged`
    is None when there is no commit yet."""
    root = str(repo.workspace)
    heads: dict[str, Side | None] = {}  # where the index differs from the last commit: the commit's side
    for change in parse_diff(staged or b""):
        side = Side(change.old_mode, change.old_sha) if change.old_sha else None
        heads[change.path] = heads.get(change.path) or side
    entries: dict[str, Entry] = {}
    skipped: set[str] = set()
    for entry in parse_index(listed):
        if entry.tag == "S" or entry.tag.islower():  # sparse checkout, assume-unchanged
            skipped.add(entry.path)
        elif entry.stage == 0:
            entries[entry.path] = entry
        elif heads.get(entry.path) is None:  # a conflict: git names the commit's side, stage 2 is the same
            heads[entry.path] = Side(entry.mode, entry.sha) if entry.stage == 2 and staged is not None else None
    untracked = {os.fsdecode(raw) for raw in new.split(b"\0") if raw and not raw.endswith(b"/")}
    listed_paths = entries.keys() | heads.keys() | untracked | skipped
    _check_paths(listed_paths)
    folders: dict[str, bool] = {}
    guarded: dict[Path, bool] = {}
    found: list[Candidate] = []
    for path in sorted(listed_paths - skipped):
        budget.check_cancel()
        entry = entries.get(path)
        old = heads[path] if path in heads else Side(entry.mode, entry.sha) if entry and staged is not None else None
        if SUBMODULE in (entry.mode if entry else 0, old.mode if old else 0):
            continue
        if old is not None and stat.S_ISREG(old.mode):
            old = Side(_git_mode(old.mode), old.sha)  # very old commits hold modes like 100664
        info = _look(root, path, folders)
        seen = _seen(repo, info, old.mode if old else entry.mode if entry else None)
        if old is None and seen is None:
            continue
        same, clean = _stat_matches(entry, info, index_time) if entry and info else (False, False)
        if clean and entry and old == Side(seen.mode if seen else 0, entry.sha):
            continue
        protected = paths.is_protected(repo.workspace / path, guarded)
        staged_id = entry.sha if entry else None
        same_size = bool(entry and info and old and entry.sha == old.sha and entry.size == info.st_size)
        candidate = Candidate(path, old, seen, staged_id, same_size, same, clean, protected)
        if not protected or candidate.changed_by_facts():
            found.append(candidate)
    return found


# what git says about the candidates


@dataclass(frozen=True)
class _Attributes:
    filtered: frozenset[str]
    converted: Mapping[str, Conversion]


async def _attributes(repo: RepoGit, names: Collection[str]) -> _Attributes:
    """Which files git changes between disk and commit: by a program, a keyword or an encoding (never compared), or only
    in their line endings."""
    if not names:
        return _Attributes(frozenset(), {})
    raw = await repo.run(
        "check-attr", "--stdin", "-z", "filter", "text", "eol", "crlf", "ident", "working-tree-encoding",
        stdin=b"".join(os.fsencode(n) + b"\0" for n in names),
    )  # fmt: skip

    def split() -> _Attributes:
        fields = raw.split(b"\0")
        found: dict[bytes, dict[bytes, bytes]] = {}
        for name, key, value in zip(fields[0::3], fields[1::3], fields[2::3], strict=False):
            found.setdefault(name, {})[key] = value
        filtered = {os.fsdecode(n) for n, values in found.items() if _is_filtered(values)}
        conversions = ((os.fsdecode(n), _conversion(values, repo.autocrlf)) for n, values in found.items())
        converted = {name: how for name, how in conversions if how is not None and name not in filtered}
        return _Attributes(frozenset(filtered), converted)

    return await asyncio.to_thread(split)


def _is_filtered(values: Mapping[bytes, bytes]) -> bool:
    keys = (b"filter", b"ident", b"working-tree-encoding")
    return any(values.get(key, b"unspecified") not in (b"unspecified", b"unset") for key in keys)


def _conversion(values: Mapping[bytes, bytes], autocrlf: bool) -> Conversion | None:
    text = values.get(b"text", b"unspecified")
    if text == b"unspecified":
        text = values.get(b"crlf", b"unspecified")  # the old name of `text`
    if text == b"unset":
        return None
    if text == b"auto":
        return "auto"
    if text in (b"set", b"input") or values.get(b"eol") in (b"lf", b"crlf"):
        return "always"
    return "auto" if autocrlf else None


async def _sizes(repo: RepoGit, shas: Collection[str]) -> dict[str, int]:
    """The size of each committed content; one that is missing (a partial clone) is left out."""
    if not shas:
        return {}
    try:
        raw = await repo.run("cat-file", "--batch-check", stdin="".join(f"{s}\n" for s in shas).encode())
    except GitError:
        return {}
    headers = (line.split() for line in raw.splitlines())
    return {h[0].decode(): int(h[2]) for h in headers if len(h) == 3 and h[1] == b"blob"}


async def _blobs(repo: RepoGit, shas: Sequence[str], sizes: Mapping[str, int]) -> dict[str, bytes]:
    """The committed contents of known size, at most `BLOB_LIMIT` bytes of them; what git cannot give is left out."""
    chosen: list[str] = []
    total = 0
    for sha in dict.fromkeys(shas):
        size = sizes.get(sha)
        if size is not None and size <= DIFF_BYTES and total + size <= BLOB_LIMIT:
            chosen.append(sha)
            total += size
    if not chosen:
        return {}
    try:
        raw = await repo.run("cat-file", "--batch", stdin="".join(f"{s}\n" for s in chosen).encode())
    except GitError:
        return {}
    found: dict[str, bytes] = {}
    at = 0
    while (end := raw.find(b"\n", at)) >= 0:
        header = raw[at:end].split()
        at = end + 1
        if len(header) == 3 and header[1] == b"blob":  # otherwise `<id> missing`, on its own line
            size = int(header[2])
            found[header[0].decode()] = raw[at : at + size]
            at += size + 1
    return found


# reading files on disk


class ProtectedFile(Exception):
    """The file that was opened is a protected one: a link or a folder was swapped in after the path was checked."""


class _Guard:
    """Opens files of the workspace, and looks at each one again once it is open."""

    def __init__(self, workspace: Path, paths: ProtectedPaths) -> None:
        self._paths = paths
        fd = os.open(workspace, os.O_RDONLY | os.O_DIRECTORY | os.O_CLOEXEC)
        try:
            self._root = fd_path(fd)  # as the OS spells it, like the files' own
        finally:
            os.close(fd)

    def open(self, path: Path) -> int:
        """Raises ProtectedFile, and OSError for a link, anything but a regular file, and a file outside."""
        fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK | os.O_CLOEXEC)
        try:
            if not stat.S_ISREG(os.fstat(fd).st_mode):
                raise OSError("not a regular file")
            if self._paths.is_protected_fd(fd):
                raise ProtectedFile
            real = fd_path(fd)
            if real is not None and self._root is not None and not real.startswith(f"{self._root.rstrip('/')}/"):
                raise OSError("outside the workspace")
        except BaseException:
            os.close(fd)
            raise
        return fd


def _chunks(fd: int, budget: Budget, *, lf: bool = False) -> Iterator[bytes]:
    """The file from its start; `lf`: with every CRLF as LF."""
    os.lseek(fd, 0, os.SEEK_SET)
    held = b""
    while chunk := os.read(fd, CHUNK):
        budget.check()
        if lf:
            chunk = held + chunk
            held = b"\r" if chunk.endswith(b"\r") else b""  # its LF may be in the next chunk
            chunk = chunk.removesuffix(held).replace(b"\r\n", b"\n")
        yield chunk
    if held:
        yield held


def _blob_id(chunks: Iterator[bytes], size: int, like: str) -> str:
    """The id git gives this content, in the format of `like`."""
    header = b"blob %d\0" % size
    digest = hashlib.sha256(header) if len(like) == 64 else hashlib.sha1(header, usedforsecurity=False)
    for chunk in chunks:
        digest.update(chunk)
    return digest.hexdigest()


# The bytes git counts as not printable: control characters except \b \t \n \f \r and escape.
_CONTROL = bytes(set(range(32)) - set(b"\b\t\n\f\r\033")) + b"\x7f"


class _Text:
    """git's own guess whether content is text (`gather_stats` and `convert_is_binary` in its convert.c), fed with
    chunks whose CRLFs are LF already: a CR that is left stands alone."""

    def __init__(self) -> None:
        self.size = 0
        self._ends = 0
        self._control = 0
        self._refused = False
        self._last = b""

    def add(self, chunk: bytes) -> None:
        self.size += len(chunk)
        self._ends += chunk.count(b"\n")
        self._control += len(chunk) - len(chunk.translate(None, _CONTROL))
        self._refused = self._refused or b"\0" in chunk or b"\r" in chunk
        self._last = chunk[-1:] or self._last

    def binary(self) -> bool:
        printable = self.size - self._ends - self._control
        control = self._control - (self._last == b"\x1a")  # an end-of-file mark of old
        return self._refused or printable // 128 < control


def _holds(
    path: Path, old: Side, size: int | None, convert: Conversion | None, guard: _Guard, budget: Budget
) -> bool:
    """Does the file hold the committed content (`size`: its size, None when unknown), line endings aside where git
    converts them? Raises OSError, ProtectedFile, and TooLarge when the time is used up."""
    budget.check()
    if stat.S_ISLNK(os.lstat(path).st_mode):
        target = os.readlink(os.fsencode(path))
        return _blob_id(iter([target]), len(target), old.sha) == old.sha
    fd = guard.open(path)
    try:
        on_disk = os.fstat(fd).st_size
        if (size is None or size == on_disk) and _blob_id(_chunks(fd, budget), on_disk, old.sha) == old.sha:
            return True
        if convert is None or (size is not None and on_disk < size):
            return False
        text = _Text()
        for chunk in _chunks(fd, budget, lf=True):
            text.add(chunk)
        if text.size == on_disk or (size is not None and text.size != size):
            return False
        if convert == "auto" and text.binary():
            return False
        return _blob_id(_chunks(fd, budget, lf=True), text.size, old.sha) == old.sha
    finally:
        os.close(fd)


def _content(path: Path, guard: _Guard) -> bytes:
    """What the file (or the link) holds now, at most `DIFF_BYTES`; a longer one is TooLarge."""
    if stat.S_ISLNK(os.lstat(path).st_mode):
        return os.readlink(os.fsencode(path))
    fd = guard.open(path)
    try:
        data = b""
        while chunk := os.read(fd, DIFF_BYTES + 1 - len(data)):
            data += chunk
        if len(data) > DIFF_BYTES:
            raise TooLarge("bytes")
        return data
    finally:
        os.close(fd)


def _as_committed(new: bytes, old: bytes, convert: Conversion | None) -> bytes:
    """`new` with the line endings git would commit. A file that was committed with CRLF keeps them: git leaves those
    alone, and every line would show as changed."""
    if convert is None or b"\r\n" not in new or b"\r\n" in old:
        return new
    converted = new.replace(b"\r\n", b"\n")
    if convert == "auto":
        text = _Text()
        text.add(converted)
        if text.binary():
            return new
    return converted


# from candidates to items


@dataclass(frozen=True)
class Change:
    """A file that differs from the last commit."""

    entry: DiffEntry
    new_size: int | None
    old_size: int | None = None
    note: str | None = None  # why its content was not looked at
    convert: Conversion | None = None

    @property
    def countable(self) -> bool:
        return self.note is None and self.entry.old_sha != self.entry.new_sha


def _other_size(c: Candidate, size: int | None, convert: Conversion | None) -> bool:
    """Does the size alone prove another content? Converting line endings only makes a file shorter."""
    if size is None or c.seen is None:
        return False
    return c.seen.size != size if convert is None else c.seen.size < size


def _confirm(
    repo: RepoGit,
    candidates: Sequence[Candidate],
    attributes: _Attributes,
    sizes: Mapping[str, int],
    paths: ProtectedPaths,
    budget: Budget,
) -> tuple[list[Change], int, int]:
    """The candidates that did change, up to the list's limit; how many more did; and how many could not be compared in
    time. Those are not said to have changed: most files that were only touched did not."""
    guard = _Guard(repo.workspace, paths)
    changes: list[Change] = []
    more = unchecked = 0
    for c in candidates:
        budget.check_cancel()
        note: str | None = None
        convert = attributes.converted.get(c.path) if c.regular else None
        # A converted file is not what the index holds: it can still be the committed one (`git add --renormalize`).
        clean = c.clean and (convert is None or c.old is None or c.staged == c.old.sha)
        new_sha = None if c.seen is None else c.staged if clean else ON_DISK
        if c.protected:
            note = PROTECTED
        elif c.regular and c.path in attributes.filtered:
            if not c.changed_by_facts():
                continue
            note = NOT_COMPARED
        elif c.old is None or c.seen is None or clean:
            pass  # new, deleted, or known from the index
        elif not _other_size(c, sizes.get(c.old.sha), convert):
            try:
                if _holds(repo.workspace / c.path, c.old, sizes.get(c.old.sha), convert, guard, budget):
                    new_sha = c.old.sha
            except TooLarge:
                if c.seen.mode == c.old.mode:
                    unchecked += 1
                    continue
            except ProtectedFile:
                note = PROTECTED
            except OSError:
                note = UNAVAILABLE
        old_mode, old_sha = c.old or (0, None)
        new_mode = c.seen.mode if c.seen else 0
        if note is None and (old_mode, old_sha) == (new_mode, new_sha):
            continue
        if len(changes) >= FILE_LIST_LIMIT:
            more += 1
            continue
        entry = DiffEntry(c.path, old_mode, old_sha, new_mode, new_sha)
        changes.append(Change(entry, c.seen.size if c.seen else None, note=note, convert=convert))
    return changes, more, unchecked


def _items(
    repo: RepoGit, changes: Sequence[Change], blobs: Mapping[str, bytes], paths: ProtectedPaths, budget: Budget
) -> list[DiffItem]:
    guard = _Guard(repo.workspace, paths)
    return [_item(repo, change, blobs, guard, budget) for change in changes]


def _item(repo: RepoGit, change: Change, blobs: Mapping[str, bytes], guard: _Guard, budget: Budget) -> DiffItem:
    budget.check_cancel()
    counts: tuple[int, int] | None = None
    binary = False
    entry = change.entry
    old = blobs.get(entry.old_sha) if entry.old_sha else b""
    if change.countable and old is not None and not budget.expired() and (change.new_size or 0) <= DIFF_BYTES:
        try:
            new = _as_committed(_content(repo.workspace / entry.path, guard), old, change.convert) if entry.new_sha else b""
            counts = count_lines(old, new, budget.within(DIFF_SECONDS))
            binary = counts is None
        except TooLarge:  # too much work for one file, unless it was the list's own time that ran out
            change = change if budget.expired() else replace(change, note=TOO_BIG)
        except ProtectedFile:
            change = replace(change, note=PROTECTED)
        except OSError:
            change = replace(change, note=UNAVAILABLE)
    return make_item(entry, change.old_size, change.new_size, binary=binary, counts=counts, note=change.note)


# one file


async def load_uncommitted(diff: Uncommitted, item: DiffItem, paths: ProtectedPaths) -> FileDiff:
    """The diff of one file as it is on disk now. What cannot be shown is a line that says why."""
    if item.note == PROTECTED:
        return FileDiff(item, (f"{PROTECTED}: the contents are not shown",), (), 0)
    if item.note == NOT_COMPARED:
        return FileDiff(item, (NOT_COMPARED,), (), 0)
    old: bytes | None = b""
    if item.old_sha is not None and (item.old_size or 0) <= DIFF_BYTES:
        sizes = {item.old_sha: item.old_size} if item.old_size is not None else await _sizes(diff.repo, [item.old_sha])
        old = (await _blobs(diff.repo, [item.old_sha], sizes)).get(item.old_sha)
    return await in_thread(lambda b: _load(diff, item, old, paths, b), Budget(threading.Event(), DIFF_SECONDS))


def _load(diff: Uncommitted, item: DiffItem, old: bytes | None, paths: ProtectedPaths, budget: Budget) -> FileDiff:
    def only(text: str) -> FileDiff:
        return FileDiff(item, (text,), (), 0)

    path = diff.workspace / item.path
    seen = _seen(diff.repo, _look(str(diff.workspace), item.path, {}), item.old_mode or None)
    if seen is None and item.status != "D":
        return only("the file is gone")
    if paths.is_protected(path):
        return only(f"{PROTECTED}: the contents are not shown")
    new_size = seen.size if seen else 0
    if max(item.old_size or 0, new_size) > DIFF_BYTES:
        return only(f"{TOO_BIG}: {item.old_size or 0} \u2192 {new_size} bytes")
    if old is None:
        return only(f"{UNAVAILABLE}: git does not have the committed content here")
    try:
        new = _content(path, _Guard(diff.workspace, paths)) if seen else b""
    except ProtectedFile:
        return only(f"{PROTECTED}: the contents are not shown")
    except TooLarge:
        return only(f"{TOO_BIG}: the file is growing")
    except OSError:
        return only(f"{UNAVAILABLE}: the file cannot be read")
    if seen and stat.S_ISREG(seen.mode):
        new = _as_committed(new, old, diff.converted.get(item.path))
    return compare(item, old, new, item.old_mode, seen.mode if seen else 0, budget)
