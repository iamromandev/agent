"""The private file of connected providers: what it accepts, how it is written, what a failure leaves
(R9-R11, NFR3, AC7-AC9)."""

from __future__ import annotations

import json
import multiprocessing
import os
import stat
import traceback
from collections.abc import Callable
from pathlib import Path

import pytest

from engine import privatefile
from engine.provider.connected import MAX_REFUSED_KEYS, Connected, ConnectedStore, StoreRefused, with_saved_keys
from engine.provider.keys import SavedKey, Secret, clean_key

KEY = "fake-key-0123456789"
URL = "https://api.example.com/v1"


def _allowed() -> None:
    return None


@pytest.fixture
def ws(tmp_path: Path) -> Path:
    folder = tmp_path / "ws"
    folder.mkdir()
    return folder


@pytest.fixture
def path(tmp_path: Path) -> Path:
    return tmp_path / "data" / "agent" / "providers.json"


def _write(path: Path, providers: object, version: object = 1, mode: int = 0o600) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"version": version, "providers": providers}))
    path.chmod(mode)


def _names(store: ConnectedStore) -> list[str]:
    return [entry.name for entry in store.read()]


BAD_KEYS = {"short": "8 characters", "x" * 4097: "4,096", "with a space": "spaces", "caf\u00e9-key-0123": "ASCII", " \n": "no key"}


def test_a_bad_key_is_refused_without_being_repeated() -> None:
    # Bug caught (R5): the refusal quotes what was typed, or a key that no header can carry is saved.
    for text, reason in BAD_KEYS.items():
        with pytest.raises(ValueError, match=reason) as info:
            clean_key(text)
        assert text not in repr(info.value) and info.value.__context__ is None


def test_no_object_that_holds_a_key_shows_it() -> None:
    # Bug caught: a crash screen or a log prints a local variable, and the key with it.
    secret = clean_key(f"  {KEY}\r\n")
    saved = SavedKey(secret)
    assert secret.reveal() == saved.get() == KEY
    for value in (secret, saved, Connected("p", URL, secret), [secret], {"k": saved}):
        assert KEY not in f"{value!r} {value}"
    saved.clear()
    assert saved.get() == ""


def test_what_is_saved_is_read_back_from_a_private_file(ws: Path, path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # Bug caught (AC7): the file (or the temporary one it starts as) can be read by others for a moment.
    modes: list[int] = []
    replace = os.replace

    def spy(src: str, dst: Path) -> None:
        modes.append(stat.S_IMODE(os.stat(src).st_mode))
        replace(src, dst)

    monkeypatch.setattr(privatefile.os, "replace", spy)
    before = os.umask(0)
    try:
        store = ConnectedStore(path, ws)
        store.save(Connected("openai", "https://api.openai.com/v1", key_env="OPENAI_API_KEY"), _allowed)
        store.save(Connected("mine", f"{URL}/", Secret(KEY)), _allowed)
    finally:
        os.umask(before)

    assert modes == [0o600, 0o600] and stat.S_IMODE(path.stat().st_mode) == 0o600
    mine, openai = store.read()
    assert (mine.name, mine.base_url, mine.key and mine.key.reveal()) == ("mine", URL, KEY)
    assert (openai.key, openai.key_env) == (None, "OPENAI_API_KEY")
    assert store.remove("mine", _allowed) and not store.remove("mine", _allowed)
    assert _names(store) == ["openai"] and KEY not in path.read_text()


def _link(path: Path) -> None:
    real = path.with_name("elsewhere.json")
    path.rename(real)
    path.symlink_to(real)


def _fifo(path: Path) -> None:
    path.unlink()
    os.mkfifo(path, 0o600)


def _with_locals(error: BaseException) -> str:
    """The traceback as a crash screen shows it: with local variables, and the errors that led to it."""
    return "".join(traceback.TracebackException.from_exception(error, capture_locals=True).format())


BROKEN: list[tuple[str, Callable[[Path], object], str]] = [
    ("link", _link, "is a link"),
    ("fifo", _fifo, "not a regular file"),
    ("group", lambda p: p.chmod(0o640), "chmod 600"),
    ("others", lambda p: p.chmod(0o604), "chmod 600"),
    ("json", lambda p: p.write_text(f'{{"key": "{KEY}", '), "not valid"),
    ("large", lambda p: p.write_bytes(p.read_bytes() + b" " * (1 << 20)), "larger"),
    ("newer", lambda p: _write(p, {}, version=2), "newer version"),
    ("true", lambda p: _write(p, {}, version=True), "not valid"),
    ("preset", lambda p: _write(p, {"openrouter": {"baseURL": URL, "key": KEY}}), "openrouter"),
    ("http", lambda p: _write(p, {"p": {"baseURL": "http://example.com/v1", "key": KEY}}), "https"),
    ("bad key", lambda p: _write(p, {"p": {"baseURL": URL, "key": f"{KEY} x"}}), "spaces"),
    ("two keys", lambda p: _write(p, {"p": {"baseURL": URL, "key": KEY, "keyEnv": "K"}}), "both"),
]


UNREAD = ("link", "fifo", "large", "newer", "true")  # never followed or waited for, or no key in it


def test_a_file_that_is_not_safe_is_refused_and_never_overwritten(ws: Path, tmp_path: Path) -> None:
    # Bug caught (AC8, AC9): a key someone else could read or plant is used, a preset's key goes to another address, or
    # `/connect` replaces a file it could not read (and the keys in it), or a crash screen shows what was in it.
    wrong = []
    for name, spoil, reason in BROKEN:
        path = tmp_path / name / "providers.json"
        _write(path, {"p": {"baseURL": URL, "key": KEY}})
        spoil(path)
        before = os.lstat(path)
        store = ConnectedStore(path, ws)
        for use in (store.read, lambda s=store: s.save(Connected("new", URL), _allowed), lambda s=store: s.remove("p", _allowed)):
            try:
                use()
                wrong.append((name, "accepted"))
            except StoreRefused as error:
                if reason not in str(error) or KEY in _with_locals(error) or error.__context__ is not None:
                    wrong.append((name, str(error)))
        values = store.with_refused_keys({})
        known = KEY in values.values()
        if known is (name in UNREAD):  # the redactor learns the key: a command can still print the file (R21)
            wrong.append((name, f"key known: {known}"))
        if name == "bad key" and values != {"P_API_KEY": KEY}:  # the part that can be a key, and nothing shorter
            wrong.append((name, f"keys: {sorted(values)}"))
        del values  # the next row's traceback shows this frame's variables
        after = os.lstat(path)
        if (before.st_ino, before.st_size, before.st_mtime_ns) != (after.st_ino, after.st_size, after.st_mtime_ns):
            wrong.append((name, "overwritten"))
    assert not wrong


def test_a_file_of_another_user_is_refused(ws: Path, path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # Bug caught (AC9): another account's file decides where requests go.
    _write(path, {"p": {"baseURL": URL}})
    monkeypatch.setattr(os, "getuid", lambda: path.stat().st_uid + 1)
    with pytest.raises(StoreRefused, match="another user"):
        ConnectedStore(path, ws).read()


def test_a_place_that_cannot_hold_the_file_is_said_before_a_key_is_asked_for(tmp_path: Path, ws: Path) -> None:
    # Bug caught: `/connect` asks for a key it can't save, or a repository ships its own provider file.
    locked = tmp_path / "locked"
    locked.mkdir(mode=0o500)
    inside = ws / "agent" / "providers.json"
    _write(inside, {"p": {"baseURL": URL}})
    cases = {
        "no data folder": None,
        "absolute": Path("data/agent/providers.json"),
        "workspace": inside,
        "write": locked / "agent" / "providers.json",
    }
    for reason, path in cases.items():
        refusal = ConnectedStore(path, ws).refusal()
        assert refusal is not None and reason in refusal
        with pytest.raises(StoreRefused, match=reason):
            ConnectedStore(path, ws).save(Connected("p", URL), _allowed)
    with pytest.raises(StoreRefused, match="workspace"):
        ConnectedStore(inside, ws).read()
    assert ConnectedStore(tmp_path / "new" / "providers.json", ws).refusal() is None


def test_a_failed_write_keeps_the_old_file_and_leaves_no_copy_of_the_key(
    ws: Path, path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Bug caught (NFR3): a full disk loses every provider, or the new key stays behind in a temporary file.
    store = ConnectedStore(path, ws)
    store.save(Connected("old", URL), _allowed)
    before = path.read_bytes()

    def full(src: object, dst: object) -> None:
        raise OSError(28, f"No space left {KEY}")

    monkeypatch.setattr(privatefile.os, "replace", full)
    with pytest.raises(StoreRefused, match="ENOSPC") as info:
        store.save(Connected("new", URL, Secret(KEY)), _allowed)
    assert KEY not in _with_locals(info.value) and info.value.__context__ is None
    assert path.read_bytes() == before
    assert sorted(p.name for p in path.parent.iterdir()) == ["providers.json", "providers.json.lock"]


@pytest.mark.parametrize("found", [True, False])
def test_a_copy_left_by_a_crash_is_deleted_by_the_next_change(ws: Path, path: Path, monkeypatch: pytest.MonkeyPatch, found: bool) -> None:
    # Bug caught (NFR1, NFR3): the agent is killed in mid-write; the key stays in the copy, also after `/disconnect`.
    store = ConnectedStore(path, ws)
    store.save(Connected("mine", URL, Secret(KEY)), _allowed)
    copy = path.with_name(".providers-abc123.tmp")
    copy.write_text(KEY)
    others = {path.with_name(name) for name in (".mcp-oauth-abc123.tmp", ".providers-notes.txt")}
    for other in others:
        other.write_text("not ours")
    folder, link = path.with_name(".providers-folder.tmp"), path.with_name(".providers-link.tmp")
    folder.mkdir()
    link.symlink_to(path.with_name(".providers-notes.txt"))
    with monkeypatch.context() as patched:  # without a lock it may be another process's write
        patched.setattr(privatefile, "fcntl", None)
        store.remove("gone", _allowed)
    assert copy.exists()
    if found:
        store.remove("mine", _allowed)
    else:
        path.write_bytes(path.read_bytes().replace(KEY.encode(), b"another-key-01"))
        assert not store.remove("gone", _allowed)
    assert not copy.exists() and folder.is_dir() and link.is_symlink() and all(other.exists() for other in others)
    assert KEY not in "".join(f.read_text() for f in path.parent.iterdir() if f.is_file())


def _save_many(path: Path, ws: Path, prefix: str) -> None:
    store = ConnectedStore(path, ws)
    for number in range(10):
        store.save(Connected(f"{prefix}{number}", URL), _allowed)


def test_two_processes_saving_at_once_lose_nothing(ws: Path, path: Path) -> None:
    # Bug caught (NFR3): two windows read the same old file, and the second save drops the first one's provider.
    context = multiprocessing.get_context("spawn")
    workers = [context.Process(target=_save_many, args=(path, ws, prefix)) for prefix in ("a", "b")]
    for worker in workers:
        worker.start()
    for worker in workers:
        worker.join(60)
    assert _names(ConnectedStore(path, ws)) == sorted(f"{p}{n}" for p in "ab" for n in range(10))


def test_two_secrets_under_one_label_are_both_kept(ws: Path, path: Path) -> None:
    # Bug caught (R21): the saved key takes the label of the user's own variable, whose value is then shown. And a refused
    # file with thousands of keys holds up the start, or uses up the limit on repeats or before the providers' own keys.
    known = {"OPENROUTER_API_KEY": "from-the-shell-1"}
    values = with_saved_keys(known, [Connected("openrouter", URL, Secret(KEY)), Connected("lm-x", URL)])
    assert values == {**known, "OPENROUTER_API_KEY_2": KEY}

    providers = {f"p{n}": {"baseURL": URL, "key": f"fake-own-key-{n}"} for n in range(3)}
    other = [{"key": f"fake-other-key-{n // 2}"} for n in range(6000)]  # each one twice, and ahead in the file
    path.parent.mkdir(parents=True)
    path.write_text(json.dumps({"other": other, "providers": providers, "version": 2}))
    shell = {"CONNECTED_API_KEY": "from-the-shell-1"}
    assert MAX_REFUSED_KEYS == 100
    assert ConnectedStore(path, ws).with_refused_keys(shell) == {
        **shell,
        **{f"P{n}_API_KEY": f"fake-own-key-{n}" for n in range(3)},
        **{f"CONNECTED_API_KEY_{n + 2}": f"fake-other-key-{n}" for n in range(97)},
    }
