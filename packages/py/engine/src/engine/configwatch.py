"""The config watch: a fingerprint of the agent's own configuration and trust files, compared around everything
that runs a user command, so a change a child process made is seen.

UI-free and never raises: a file that cannot be read is an `error` entry, a vanished folder is `missing`.
The fingerprint is stat-first and hashes a regular file only when its size, mtime, ctime or inode differ from the
cached entry (at most `MAX_CHECK_HASH_BYTES` per check; past that a file whose stat moved counts as changed).
Project paths are never followed (`lstat`: the project loaders refuse links, so a link is fingerprinted as one);
global and trust-store paths are followed (dotfile setups link them, and the loaders follow them): a link's entry
also holds its target's state, and a linked folder is walked, within the same bounds. A link loop is an error entry.
Inside a walk, `.git` folders and `node_modules` folders below the top level are skipped: the loaders never read them.
A trust store counts only by this workspace's entry, so another folder's trust decisions are not a change.
The workspace `.env` is not watched: it is not a trust input (no setting it holds can trust anything).
The two settings files are hashed without their top-level `tui` key (display preferences, nothing to trust), so a
`/theme` save by another agent process is not a change here; a file that is not a JSON object is hashed as bytes. For the
global one, no file and one without any other key are the same state: the first `/theme` ever makes the file.
The reaction to a change lives in `configguard.py`."""

from __future__ import annotations

import contextlib
import dataclasses
import errno
import hashlib
import itertools
import json
import os
import stat
import threading
import time
import unicodedata
from collections.abc import Callable, Generator, Iterable, Mapping, Sequence
from contextlib import AbstractContextManager, contextmanager
from dataclasses import dataclass, field
from pathlib import Path, PurePath
from typing import Literal, Protocol

from sdk.guardrails.paths import strip_firmlink
from sdk.text import escape

from engine.fileio import parse_json, read_regular

MAX_ENTRIES = 2000  # entries recorded per watched folder; the rest only counts toward its overflow entry
MAX_DEPTH = 6  # levels below a watched folder
MAX_HASH_BYTES = 1 << 20  # a larger file is compared by its stat only
MAX_CHECK_HASH_BYTES = 32 << 20  # bytes hashed per check; past that a file whose stat moved counts as changed
OVERFLOW_SCAN = 50_000  # entries past the bound that one walk looks at (stat only); the rest is a "+" on the count
_COUNT_DEPTH = 32  # how deep the overflow scan looks
KEY_CHARS = 80  # a tool's key argument in a cause
OVERFLOW = "(more entries)"

Area = Literal["project", "global", "trust", "marker", "oauth", "memory"]
Kind = Literal["file", "dir", "link", "missing", "error", "overflow", "store"]
FOLLOWED: frozenset[Area] = frozenset({"global", "trust"})  # areas whose links are followed


class TrustRevoked(OSError):
    """Project trust was revoked in this run (the config watch saw the agent's config change): nothing may trust
    the project again or write to its settings file until the next launch."""

    def __init__(
        self,
        what: str = "this",
        *,
        reason: str = "project trust was revoked in this run (the agent's config was changed by a command)",
    ) -> None:
        super().__init__(f"{what} was refused: {reason}")


class ChangedWhileRead(OSError):
    """A settings file held something the config watch hasn't accepted when a save read it: the save must not build on
    it. `shown` is the file as the user knows it; whoever shows the message escapes it."""

    def __init__(self, shown: str) -> None:
        super().__init__(f"{shown} changed while it was read; nothing was changed; try again")


@dataclass(frozen=True)
class Entry:
    """One path's fingerprint."""

    kind: Kind
    size: int = 0
    mtime_ns: int = 0
    ino: int = 0
    digest: str | None = None  # sha256 of a regular file up to MAX_HASH_BYTES
    detail: str = ""  # a link's target, an errno name, an overflow count and hash
    ctime_ns: int = 0
    target: Entry | None = None  # a followed link (global and trust areas): its target's state
    canonical: bool = False  # `digest` is a settings file's canonical hash (`tui` left out), so the size may differ

    def same(self, other: Entry) -> bool:
        """Is `other` the same state? A touch that leaves the bytes alone is not a change."""
        if self.kind != other.kind or self.detail != other.detail:
            return False
        if self.kind == "file":
            if self.digest is not None and other.digest is not None:
                # a canonical digest and a raw one never match (`_hash` prefixes the canonical form)
                return self.digest == other.digest and (self.canonical or self.size == other.size)
            return self._stamp() == other._stamp() and self.digest == other.digest
        if self.kind == "store":  # a trust store: only this workspace's entry counts (`detail` is its state)
            return self.digest == other.digest
        if self.kind == "dir":
            return self.ino == other.ino
        if self.kind == "link":
            if self.target is None or other.target is None:
                return self.target is other.target
            return self.target.same(other.target)
        if self.kind == "error":
            return self._stamp() == other._stamp()
        return True

    def _stamp(self) -> tuple[int, int, int, int]:
        return (self.size, self.mtime_ns, self.ctime_ns, self.ino)


def _base(env: Mapping[str, str], key: str, fallback: Path) -> Path:
    value = env.get(key)
    return Path(value) if value and Path(value).is_absolute() else fallback


WALKED = ("commands", "skills", "agents")


@dataclass(frozen=True)
class WatchReply:
    """The built-in memory's answer to a change in its watched folders (the guard escapes and cuts both texts)."""

    alone: str  # the whole warning when only the memory folders changed
    clause: str  # appended to the engine's warning when engine areas changed too


@dataclass(frozen=True)
class WatchedSet:
    roots: tuple[tuple[Path, Area, bool], ...]  # (path, area, is a folder walk)
    # The trust stores are shared by every folder: with a workspace, only its own entry in them is fingerprinted.
    workspace: Path | None = None
    # The MCP OAuth store counts only by the entries of this workspace's remote servers (normalised URLs). The servers
    # are known only after the loaders ran, so the runtime fills this list in (and accepts the store's state) then.
    oauth_urls: list[str] = field(default_factory=list, compare=False)
    # The folders the built-in memory (area "memory") asked to have watched: root -> owner
    # name. Added after launch by `add_roots`.
    owners: dict[Path, str] = field(default_factory=dict, compare=False)

    @classmethod
    def for_run(cls, workspace: Path, env: Mapping[str, str], home: Path) -> WatchedSet:
        """The files and folders a run watches: the project's and the global config (settings, mcp.json, commands,
        skills, agents), both trust stores, the global marker and the connected providers. Missing ones count (appearing is a
        change). Not `.env`: it is not a trust input."""
        project = workspace / ".agent"
        config = _base(env, "XDG_CONFIG_HOME", home / ".config") / "agent"
        data = _base(env, "XDG_DATA_HOME", home / ".local" / "share") / "agent"
        folders: tuple[tuple[Path, Area], ...] = ((project, "project"), (config, "global"))
        # The single files come before the folder walks, `/connect`'s (where requests and keys go) first: what else is
        # hashed never leaves them without a digest (`MAX_CHECK_HASH_BYTES`), or `holds` and `knows` would refuse every
        # change of them.
        roots: list[tuple[Path, Area, bool]] = [(data / "providers.json", "global", False)]
        for folder, area in folders:
            roots.append((folder / "settings.json", area, False))
            roots.append((folder / "mcp.json", area, False))
        roots.extend((data / name, "trust", False) for name in ("permission-trust.json", "mcp-trust.json"))
        roots.append((data / "config-changed.json", "marker", False))
        roots.append((data / "mcp-oauth.json", "oauth", False))
        for folder, area in folders:
            roots.extend((folder / name, area, True) for name in WALKED)
        return cls(tuple(roots), workspace)

    def area_of(self, path: Path) -> Area:
        for root, area, _ in self.roots:
            if path == root or root in path.parents:
                return area
        return "project"  # not reachable: every key comes from a root

    def root(self, area: Area, name: str) -> Path | None:
        """The watched root of `area` with this file name (e.g. the global `mcp.json`)."""
        return next((root for root, a, _ in self.roots if a == area and root.name == name), None)


def _name(exc: BaseException) -> str:
    code = exc.errno if isinstance(exc, OSError) else None
    return errno.errorcode.get(code, type(exc).__name__) if code else type(exc).__name__


def _error(exc: BaseException, path: Path | None = None, info: os.stat_result | None = None) -> Entry:
    """An unreadable path, with a stamp that moves when something is done behind the error: the path's own stat when
    known, else that of the nearest folder above it that can be stat'ed (a chmod there changes its ctime)."""
    if info is None and path is not None:
        for place in (path, *path.parents):
            try:
                info = os.lstat(place)
                break
            except OSError:
                continue
    if info is None:
        return Entry("error", detail=_name(exc))
    return Entry("error", info.st_size, info.st_mtime_ns, info.st_ino, detail=_name(exc), ctime_ns=info.st_ctime_ns)


class _Budget:
    """Bytes one check may still hash."""

    def __init__(self) -> None:
        self.left = MAX_CHECK_HASH_BYTES


def _canonical(raw: bytes) -> str | None:
    """A settings file's sha256 without its top-level `tui` key (display preferences, nothing to trust: a `/theme`
    save in another agent process must not look like a config change here), or None when it is not a JSON object
    (then its bytes are hashed). Prefixed, so it never equals a raw digest."""
    try:
        data = parse_json(raw.decode("utf-8"))
        if not isinstance(data, dict):
            return None
        data.pop("tui", None)
        text = json.dumps(data, sort_keys=True, separators=(",", ":"))  # ASCII: lone surrogates are written out
    except (ValueError, RecursionError):
        return None
    return hashlib.sha256(b"settings\0" + text.encode("ascii")).hexdigest()


@contextmanager
def _opened(path: Path, follow: bool) -> Generator[tuple[int, os.stat_result]]:
    """A regular file, open for reading, with its own stat from before anything is read. An entry keeps this stat, not one
    of the path: a folder swapped in between would leave another file's stamp beside this one's content, and that file
    would then pass for this one at every later check."""
    fd = os.open(path, os.O_RDONLY | os.O_NONBLOCK | (0 if follow else os.O_NOFOLLOW))
    try:
        info = os.fstat(fd)
        if not stat.S_ISREG(info.st_mode):
            raise OSError(errno.EINVAL, "not a regular file")
        yield fd, info
    finally:
        os.close(fd)


def _read(fd: int) -> bytes:
    """What an open file holds, at most one byte past the cap."""
    chunks: list[bytes] = []
    remaining = MAX_HASH_BYTES + 1
    while remaining > 0 and (chunk := os.read(fd, min(65536, remaining))):
        chunks.append(chunk)
        remaining -= len(chunk)
    return b"".join(chunks)


def _hash(path: Path, info: os.stat_result, follow: bool, budget: _Budget, canonical: bool = False) -> Entry:
    """A regular file by its sha256 (with `canonical`, of a settings file's `_canonical` form when it parses), stamp and
    content from one open file. `info` is the path's stat: a file over the cap or past the check's budget has no
    digest (it is compared by its stat) and isn't opened for that."""

    def by_stat(info: os.stat_result, digest: str | None = None, shaped: bool = False) -> Entry:
        return Entry("file", info.st_size, info.st_mtime_ns, info.st_ino, digest, ctime_ns=info.st_ctime_ns, canonical=shaped)

    most = min(MAX_HASH_BYTES, budget.left)
    if info.st_size > most:
        return by_stat(info)
    with _opened(path, follow) as (fd, info):
        if info.st_size > most:
            return by_stat(info)
        raw = _read(fd)
    budget.left -= len(raw)
    if canonical and len(raw) <= MAX_HASH_BYTES and (shape := _canonical(raw)) is not None:
        return by_stat(info, shape, True)
    return by_stat(info, hashlib.sha256(raw).hexdigest())


def _node(
    path: Path, info: os.stat_result, cached: Entry | None, follow: bool, budget: _Budget, canonical: bool = False
) -> Entry:
    """A file, a folder or something else, from its stat (of the path itself, or of a followed link's target)."""
    mode = info.st_mode
    if stat.S_ISDIR(mode):
        return Entry("dir", ino=info.st_ino)
    if stat.S_ISREG(mode):
        if (
            cached is not None
            and cached.kind == "file"
            and cached._stamp() == (info.st_size, info.st_mtime_ns, info.st_ctime_ns, info.st_ino)
        ):
            return cached  # stat-first: nothing moved, nothing is read
        try:
            return _hash(path, info, follow, budget, canonical)
        except OSError as exc:
            return _error(exc, info=info)
    # a fifo, a socket, a device: never opened
    return Entry("error", info.st_size, info.st_mtime_ns, info.st_ino, detail="NOTREGULAR", ctime_ns=info.st_ctime_ns)


DirId = tuple[int, int]


def _stat(
    path: Path, cache: Mapping[Path, Entry], follow: bool, budget: _Budget, canonical: bool = False
) -> tuple[Entry, DirId | None]:
    """The entry of one path, and the id of the folder it is (or, followed, points to), if it is one. `canonical`:
    a settings file, hashed without its `tui` key (`_canonical`)."""
    try:
        info = os.lstat(path)
    except FileNotFoundError:
        return Entry("missing"), None
    except OSError as exc:
        return _error(exc, path), None
    cached = cache.get(path)
    if not stat.S_ISLNK(info.st_mode):
        entry = _node(path, info, cached, False, budget, canonical)
        return entry, ((info.st_dev, info.st_ino) if entry.kind == "dir" else None)
    try:
        dest = os.readlink(path)
    except OSError as exc:
        return _error(exc, path, info), None
    if not follow:
        return Entry("link", detail=dest), None
    try:
        target_info = os.stat(path)
    except FileNotFoundError:
        return Entry("link", detail=dest, target=Entry("missing")), None
    except OSError as exc:  # a loop (ELOOP) or an unreadable folder on the way
        return _error(exc, path, info), None
    previous = cached.target if cached is not None and cached.kind == "link" else None
    target = _node(path, target_info, previous, True, budget, canonical)
    folder = (target_info.st_dev, target_info.st_ino) if target.kind == "dir" else None
    return Entry("link", detail=dest, target=target), folder


def _skipped(child: os.DirEntry[str], depth: int) -> bool:
    """A `.git` folder anywhere in a walk, or a `node_modules` folder below the top level: the loaders never read them
    (a skill folder itself may be called `node_modules`, so only deeper ones go). A link of that name is still kept."""
    if child.name != ".git" and (child.name != "node_modules" or depth == 0):
        return False
    try:
        return child.is_dir(follow_symlinks=False)
    except OSError:
        return False


def _walk(root: Path, cache: Mapping[Path, Entry], out: dict[Path, Entry], follow: bool, budget: _Budget) -> None:
    """Record `root` and what is below it, at most MAX_ENTRIES entries and MAX_DEPTH levels; `.git` and deeper
    `node_modules` folders are skipped (`_skipped`). What lies beyond goes
    into one overflow entry: the count and a running sha256 of each entry's name and stat (no content), so an edit
    or a rename out there changes it; that scan stops after OVERFLOW_SCAN entries (the count then ends in "+")."""
    top, top_id = _stat(root, cache, follow, budget)
    out[root] = top
    if top_id is None:
        return
    visited: set[DirId] = {top_id}
    recorded = overflow = 0
    truncated = False
    digest = hashlib.sha256()
    cap = MAX_ENTRIES + OVERFLOW_SCAN
    looked = 0
    stack: list[tuple[Path, int]] = [(root, 0)]
    while stack and not truncated:
        folder, depth = stack.pop()
        try:
            with os.scandir(folder) as it:
                children = sorted(itertools.islice(it, cap - looked + 1), key=lambda e: e.name)
        except OSError as exc:
            out[folder] = _error(exc, folder)
            continue
        for child in children:
            if _skipped(child, depth):
                continue
            if looked >= cap:
                truncated = True
                break
            looked += 1
            path = folder / child.name
            child_id: DirId | None = None
            if recorded < MAX_ENTRIES and depth < MAX_DEPTH:
                recorded += 1
                entry, child_id = _stat(path, cache, follow, budget)
                if child_id is not None and child_id in visited:
                    entry, child_id = Entry("error", detail="ELOOP"), None  # a link back to a folder already walked
                out[path] = entry
            else:
                overflow += 1
                try:
                    info = child.stat(follow_symlinks=False)
                    kind = stat.S_IFMT(info.st_mode)
                    stamp = f"{kind}\0{info.st_size}\0{info.st_mtime_ns}\0{info.st_ctime_ns}\0{info.st_ino}"
                    if stat.S_ISDIR(info.st_mode):
                        child_id = (info.st_dev, info.st_ino)
                except OSError as exc:
                    stamp = _name(exc)
                digest.update(os.fsencode(path.relative_to(root)) + b"\0" + stamp.encode() + b"\n")
            if child_id is not None and depth < _COUNT_DEPTH:
                visited.add(child_id)
                stack.append((path, depth + 1))
    if overflow or truncated:
        out[root / OVERFLOW] = Entry("overflow", detail=f"{overflow}{'+' if truncated else ''}:{digest.hexdigest()}")


def _store_state(data: object, workspace: Path) -> tuple[str, str | None]:
    """What a trust store's parsed content says about `workspace`: `absent`, `unreadable` or `entry`, with the digest of
    the entry's value."""
    if not isinstance(data, dict) or not all(isinstance(k, str) and isinstance(v, str) for k, v in data.items()):
        return "unreadable", None
    value = data.get(str(workspace))
    return ("absent", None) if value is None else ("entry", hashlib.sha256(value.encode()).hexdigest())


def _store(path: Path, workspace: Path, cache: Mapping[Path, Entry], budget: _Budget) -> Entry:
    """A trust store by `workspace`'s entry only (links followed, like the store itself): `absent` (no file, or no
    entry), `unreadable` (not a regular JSON object of strings, which trusts nothing) or `entry` with the digest of
    the value. Other folders' entries changing is not a change of this one. Stat-first like a file, and like there the
    stamp is the opened file's. A store that couldn't be read has none, so the next check reads again."""
    try:
        info = os.stat(path)
    except FileNotFoundError:
        return Entry("store", detail="absent")
    except OSError as exc:
        return _error(exc, path)
    stamp = (info.st_size, info.st_mtime_ns, info.st_ctime_ns, info.st_ino)
    cached = cache.get(path)
    if cached is not None and cached.kind == "store" and cached._stamp() == stamp:
        return cached
    try:
        with _opened(path, True) as (fd, info):
            raw = _read(fd) if info.st_size <= MAX_HASH_BYTES else None
    except OSError:
        raw = None
    if raw is None or len(raw) > MAX_HASH_BYTES:
        return Entry("store", detail="unreadable")
    budget.left -= len(raw)
    try:
        data = parse_json(raw.decode("utf-8"))
    except ValueError:
        data = None
    state, digest = _store_state(data, workspace)
    return Entry("store", info.st_size, info.st_mtime_ns, info.st_ino, digest, detail=state, ctime_ns=info.st_ctime_ns)


def _oauth_store(path: Path, urls: Sequence[str], cache: Mapping[Path, Entry], budget: _Budget) -> Entry:
    """The MCP OAuth store by the entries of `urls` only: `absent` (no file or none of them), `unreadable` (not a
    JSON object of objects) or `entry` with the digest of those entries' registration and whether they hold tokens
    (not the token values or their expiry: refreshes are routine)."""
    try:
        info = os.stat(path)
    except FileNotFoundError:
        return Entry("store", detail="absent")
    except OSError as exc:
        return _error(exc, path)
    state, digest = "unreadable", None
    try:
        raw = read_regular(path, MAX_HASH_BYTES)
        budget.left -= len(raw)
        data = parse_json(raw.decode("utf-8"))
    except (OSError, ValueError):
        data = None
    if isinstance(data, dict) and all(isinstance(v, dict) for v in data.values()):
        # Token values and expiry are left out: any agent instance refreshes them as a matter of course (an hourly
        # rewrite by a sibling instance would stop this one's servers). What counts is that the entry exists, that a
        # login (tokens) is there and the client registration, which only a login or a command changes.
        mine = {
            url: {"logged_in": data[url].get("tokens") is not None, "client_info": data[url].get("client_info")}
            for url in sorted(set(urls))
            if url in data
        }
        state = "entry" if mine else "absent"
        digest = hashlib.sha256(json.dumps(mine, sort_keys=True).encode()).hexdigest() if mine else None
    return Entry("store", info.st_size, info.st_mtime_ns, info.st_ino, digest, detail=state, ctime_ns=info.st_ctime_ns)


Form = Literal["bytes", "settings", "store"]


def _form_of(watched: WatchedSet, key: Path) -> Form:
    """How `fingerprint` compares the watched path `key`: a settings file without its `tui` key, a trust store by the
    workspace's entry, anything else by its bytes."""
    for root, area, walk in watched.roots:
        if root == key and not walk:
            if area == "trust" and watched.workspace is not None:
                return "store"
            return "settings" if area in ("project", "global") and root.name == "settings.json" else "bytes"
    return "bytes"


def _digest_of(watched: WatchedSet, key: Path, content: bytes) -> str | None:
    """The digest `fingerprint` gives the watched path `key` when it holds `content`; None for bytes that aren't a trust
    store with this workspace's entry."""
    form = _form_of(watched, key)
    if form == "store" and watched.workspace is not None:
        try:
            return _store_state(parse_json(content.decode("utf-8")), watched.workspace)[1]
        except ValueError:
            return None
    if form == "settings" and (shape := _canonical(content)) is not None:
        return shape
    return hashlib.sha256(content).hexdigest()


_NO_SETTINGS = _canonical(b"{}")


def _no_settings(entry: Entry | None) -> bool:
    """Does the global `settings.json` hold nothing: no file, or an object with at most a `tui` key? The two count as
    the same state (the user's decision, for that file only): the first `/theme` ever, in another agent process, makes
    the file. A link, or a file that isn't a JSON object, is never one."""
    if entry is None or entry.kind == "missing":
        return True
    return entry.kind == "file" and entry.canonical and entry.digest == _NO_SETTINGS


def _own(form: Form, before: Entry | None, now: Entry | None, digest: str | None) -> bool:
    """Is `now` what the agent's own write left: a regular file (or this workspace's entry) with this digest, or for a
    delete (None) nothing at all? A trust store without the entry, or one that can't be read, trusts nothing, so it is
    never a tampered one. A linked settings file (dotfiles) counts by its target, while it is the link it was."""
    if form == "store":
        return now is None or now.detail != "entry" or now.digest == digest
    if digest is None:
        return now is None or now.kind == "missing"
    if form == "settings" and now is not None and now.kind == "link":
        same_link = before is not None and before.kind == "link" and before.detail == now.detail
        now = now.target if same_link else None
    return now is not None and now.kind == "file" and now.digest == digest


def fingerprint(watched: WatchedSet, cache: Mapping[Path, Entry]) -> dict[Path, Entry]:
    """The state of every watched path. Never raises; follows links only in the global and trust areas."""
    out: dict[Path, Entry] = {}
    budget = _Budget()
    for root, area, walk in watched.roots:
        follow = area in FOLLOWED
        try:
            if area == "trust" and watched.workspace is not None:
                out[root] = _store(root, watched.workspace, cache, budget)
            elif area == "oauth":
                out[root] = _oauth_store(root, watched.oauth_urls, cache, budget)
            elif walk:
                _walk(root, cache, out, follow, budget)
            else:
                out[root] = _stat(root, cache, follow, budget, _form_of(watched, root) == "settings")[0]
        except Exception as exc:  # a bug or an odd file system: the path counts as unreadable, the check goes on
            out[root] = _error(exc)
    return out


@dataclass(frozen=True)
class Cause:
    text: str  # escaped and cut: what ran when the change was seen

    @staticmethod
    def tool(name: str, key: str | None) -> Cause:
        shown = escape(name)
        return Cause(f"{shown} ({escape(key[:KEY_CHARS])})" if key else shown)

    @staticmethod
    def hook(event: str) -> Cause:
        return Cause(f"hook {escape(event)}")

    @staticmethod
    def background() -> Cause:
        return Cause("a background process or terminal (during the turn)")


@dataclass(frozen=True)
class Change:
    at: float
    cause: Cause
    paths: tuple[Path, ...]
    areas: frozenset[Area]


def _alias(root: Path) -> Path:
    """`root` with its folder resolved (not its last part: a link there is itself watched)."""
    try:
        return root.parent.resolve() / root.name
    except (OSError, RuntimeError):
        return root


def _spellings(path: Path) -> set[str]:
    """The path as given and resolved, without a macOS firmlink prefix, NFC and lower-cased (APFS ignores case)."""
    return {unicodedata.normalize("NFC", strip_firmlink(str(p))).lower() for p in (path, _alias(path))}


def _overlaps(a: Path, b: Path) -> bool:
    """Is one of the two folders the other or inside it, in any spelling?"""
    for x in map(PurePath, _spellings(a)):
        for y in map(PurePath, _spellings(b)):
            if x == y or x in y.parents or y in x.parents:
                return True
    return False


class ConfigWatch:
    """The baseline and the comparisons. Check points call `check`; the agent's own writes run inside `own_bytes(path)`
    or `own_delete(path)`, which accept only what the agent did, or, where whatever is there may be accepted, inside
    `own_write(paths)` or call `accept(paths)`. Synchronous and cheap (stat only) so it can run between any two steps;
    safe to call from several threads (one comparison at a time). `on_change` is called outside the lock; a change seen
    before there is one is kept and handed over by `listen`."""

    def __init__(self, watched: WatchedSet, on_change: Callable[[Change], None] | None = None) -> None:
        self._watched = watched
        self._on_change = on_change
        self._lock = threading.RLock()
        self._unheard: list[Change] = []
        self._aliases = tuple((root, _alias(root)) for root, _, _ in watched.roots)
        self._baseline = fingerprint(watched, {})

    @property
    def watched(self) -> WatchedSet:
        return self._watched

    def add_roots(self, owner: str, folders: Sequence[Path], area: Area = "memory") -> list[str]:
        """Watch `owner`'s folders (area `memory`, the built-in memory's folders; links not followed). The state
        now is their baseline: nothing is reported for it. A folder that equals, contains or lies inside an existing
        root is refused with a warning."""
        warnings: list[str] = []
        with self._lock:
            roots = list(self._watched.roots)
            owners = dict(self._watched.owners)
            added: list[Path] = []
            for folder in folders:
                shown = f"{escape(owner)}: watched folder {escape(str(folder))}"
                if not folder.is_absolute():
                    warnings.append(f"{shown} is not absolute; not watched")
                    continue
                clash = next((root for root, _, _ in roots if _overlaps(folder, root)), None)
                if clash is not None:
                    other = owners.get(clash)
                    what = f"{escape(other)}'s" if other is not None else "the agent's config"
                    warnings.append(f"{shown} overlaps {what}; not watched")
                    continue
                roots.append((folder, area, True))
                owners[folder] = owner
                added.append(folder)
            if not added:
                return warnings
            self._watched = dataclasses.replace(self._watched, roots=tuple(roots), owners=owners)  # same `oauth_urls` list
            self._aliases = tuple((root, _alias(root)) for root, _, _ in roots)
            fresh = fingerprint(WatchedSet(tuple((f, area, True) for f in added), self._watched.workspace), {})
            self._baseline = {**self._baseline, **fresh}
        return warnings

    def listen(self, on_change: Callable[[Change], None]) -> None:
        """Hear every change from now on, and those seen before there was a listener."""
        with self._lock:
            self._on_change = on_change
            unheard, self._unheard = self._unheard, []
        for change in unheard:
            self._deliver(on_change, change)

    def check(self, cause: Cause) -> Change | None:
        """Compare with the baseline. A difference becomes the new baseline (so it is reported once) and goes to
        `on_change`; a failing listener never breaks the caller."""
        return self._compare(cause, set())

    def accept(self, paths: Iterable[Path]) -> Change | None:
        """The agent wrote these watched paths itself: their new state (and a folder the write created on the way)
        becomes the baseline unreported. Any other difference is reported, as a background change, by this call."""
        keys = {key for path in paths if (key := self._key(path)) is not None}
        return self._compare(Cause.background(), keys)

    @contextmanager
    def own_write(self, paths: Iterable[Path]) -> Generator[None]:
        """Around the agent's own write of `paths`: whatever changed before is checked first (as background), and what is
        at `paths` afterwards is accepted, whoever wrote it: a change another process makes to them while the block runs,
        or before this looks, is adopted too. `own_bytes` and `own_delete` leave no such gap. Only for files where nothing
        that is adopted can grant trust: the global marker (one that is there only makes the next launch ask) and the MCP
        login store (a login isn't trust)."""
        named = tuple(paths)
        self.check(Cause.background())
        try:
            yield
        finally:
            self.accept(named)

    @contextmanager
    def own_bytes(self, path: Path) -> Generator[Callable[[bytes], None]]:
        """Around the agent's own write of one file: the block hands what it wrote to the callable it gets. Whatever
        changed before is checked first (as background). Afterwards the file is accepted only when it holds those bytes,
        by what the watch compares: a settings file without its `tui` key, a trust store by this workspace's entry (or
        without one: it trusts nothing), any other file exactly. With other content, when nothing was handed over or when
        the block raised, this is an ordinary background check, which reports a difference like any command's."""
        self.check(Cause.background())
        written: tuple[Path, str | None] | None = None  # never the bytes: they may hold a key

        def wrote(content: bytes) -> None:
            nonlocal written
            key = self._key(path)
            written = (key, _digest_of(self._watched, key, content)) if key is not None else None

        done = False
        try:
            yield wrote
            done = True
        finally:
            self._compare(Cause.background(), set(), written if done else None)

    @contextmanager
    def own_delete(self, path: Path) -> Generator[None]:
        """Around the agent's own delete of one file, like `own_bytes`: afterwards only its absence is accepted. A file
        that is there again, or any difference when the block raised, is reported."""
        self.check(Cause.background())
        done = False
        try:
            yield
            done = True
        finally:
            key = self._key(path)
            self._compare(Cause.background(), set(), (key, None) if done and key is not None else None)

    def knows(self, path: Path, content: bytes | None) -> bool:
        """Is this content (None: there was no file) what the baseline holds for the file, by what the watch compares
        (see `own_bytes`)? For a settings file that is about to be built on: one that was changed for that read and put
        back shows no difference to `check`. A followed link counts by its target. Looks at nothing on disk. A path that
        isn't watched always matches; one whose content the baseline doesn't know never does."""
        with self._lock:
            key = self._key(path)
            if key is None:
                return True
            entry = self._baseline.get(key)
            watched = self._watched
        if key == watched.root("global", "settings.json") and _no_settings(entry):
            return content is None or _canonical(content) == _NO_SETTINGS
        if entry is not None and entry.kind == "link":
            if entry.target is None:  # a link that isn't followed
                return False
            entry = entry.target
        if entry is None or entry.kind == "missing":
            return content is None
        return content is not None and entry.digest is not None and entry.digest == _digest_of(watched, key, content)

    def holds(self, path: Path, digest: str | None) -> bool:
        """Is this what the baseline holds for the file: the sha256 of the bytes that were read, or None when there was no
        file? For bytes that are about to be used: a file that was changed for that read and put back shows no difference
        to `check`. Looks at nothing on disk. A path that isn't watched always matches; one whose content the baseline
        doesn't know (a link, an error, a file too large to hash) never does. Not for a `settings.json`, whose digest leaves
        a key out (`knows`)."""
        with self._lock:
            key = self._key(path)
            if key is None:
                return True
            entry = self._baseline.get(key)
        if entry is None or entry.kind == "missing":
            return digest is None
        return digest is not None and entry.digest == digest

    def watches(self, path: Path) -> bool:
        """Is `path` (or a spelling of it through a resolved parent folder) a watched path?"""
        return self._key(path) is not None

    def _key(self, path: Path) -> Path | None:
        for root, alias in self._aliases:
            for base in (root, alias):
                if path == base or base in path.parents:
                    return root / path.relative_to(base)
        return None

    def _compare(self, cause: Cause, adopt: set[Path], exact: tuple[Path, str | None] | None = None) -> Change | None:
        """`adopt`: watched paths whose state is accepted unseen. `exact`: a watched path that is accepted too if it is
        what the agent left there (`_own`: this digest, or None for a delete) in the one fingerprint taken here, the one
        that becomes the baseline."""
        with self._lock:
            before = self._baseline
            now = fingerprint(self._watched, before)
            if exact is not None:
                key, digest = exact
                if _own(_form_of(self._watched, key), before.get(key), now.get(key), digest):
                    adopt = {*adopt, key}
            differ = {p for p in before.keys() | now.keys() if p not in before or p not in now or not before[p].same(now[p])}
            settings = self._watched.root("global", "settings.json")
            if settings in differ and _no_settings(before.get(settings)) and _no_settings(now.get(settings)):
                differ.discard(settings)
            adopted = set(adopt)
            for key in adopt:
                for parent in key.parents:  # folders the own write created on its way to the file
                    made = parent in now and now[parent].kind == "dir"
                    if not made or (parent in before and before[parent].kind != "missing"):
                        break
                    adopted.add(parent)
            changed = sorted(differ - adopted, key=str)
            self._baseline = now
            if not changed:
                return None
            change = Change(time.time(), cause, tuple(changed), frozenset(self._watched.area_of(p) for p in changed))
            on_change = self._on_change
            if on_change is None:
                self._unheard.append(change)
                return change
        self._deliver(on_change, change)
        return change

    @staticmethod
    def _deliver(on_change: Callable[[Change], None], change: Change) -> None:
        with contextlib.suppress(Exception):
            on_change(change)


class Watch(Protocol):
    """What a check point needs: `ConfigWatch`, or `NullWatch` for an agent or a rule set built without one."""

    def check(self, cause: Cause) -> Change | None: ...

    def accept(self, paths: Iterable[Path]) -> Change | None: ...

    def own_write(self, paths: Iterable[Path]) -> AbstractContextManager[None]: ...

    def own_bytes(self, path: Path) -> AbstractContextManager[Callable[[bytes], None]]: ...

    def own_delete(self, path: Path) -> AbstractContextManager[None]: ...

    def knows(self, path: Path, content: bytes | None) -> bool: ...

    def holds(self, path: Path, digest: str | None) -> bool: ...

    def watches(self, path: Path) -> bool: ...


class NullWatch:
    """A watch that sees nothing: the default for an agent or a rule set built without one."""

    def check(self, cause: Cause) -> Change | None:
        return None

    def accept(self, paths: Iterable[Path]) -> Change | None:
        return None

    @contextmanager
    def own_write(self, paths: Iterable[Path]) -> Generator[None]:
        yield

    @contextmanager
    def own_bytes(self, path: Path) -> Generator[Callable[[bytes], None]]:
        yield lambda content: None

    @contextmanager
    def own_delete(self, path: Path) -> Generator[None]:
        yield

    def knows(self, path: Path, content: bytes | None) -> bool:
        return True

    def holds(self, path: Path, digest: str | None) -> bool:
        return True

    def watches(self, path: Path) -> bool:
        return False
