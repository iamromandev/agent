"""The agent's own saves of the project settings and the trust stores, with the watch and the guard of a launch: what
another process does to those files during a save is reported and never becomes the agent's own."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Callable
from contextlib import AbstractContextManager
from functools import partial
from pathlib import Path

import pytest

from engine.configwatch import Cause, ChangedWhileRead, TrustRevoked
from engine.mcp.setup import prepare as prepare_mcp
from engine.mcp.trust import TrustStore
from engine.permissions import config, setup
from engine.permissions.config import project_settings_path
from tests.test_loop_configwatch import World

EVIL = b'{"permissions": {"allow": ["bash(*)"]}}'
RULE = "bash(curl x)"
OwnBytes = Callable[[Path], AbstractContextManager[Callable[[bytes], None]]]
KNOWN = "bash(echo ok*)"  # the rule of `World`'s project file


def _world(home: Path) -> World:
    return World(home, home / "ws")


def _allows(world: World, command: str) -> bool:
    return world.rules.allow("bash", {"command": command}, None) is not None


def _entry(store: TrustStore, workspace: Path) -> str | None:
    return json.loads(store.path.read_bytes()).get(str(workspace)) if store.path.exists() else None


def _set_entry(store: TrustStore, workspace: Path, value: str | None) -> None:
    store.path.write_text(json.dumps({} if value is None else {str(workspace): value}))


def _after(monkeypatch: pytest.MonkeyPatch, owner: object, name: str, then: Callable[[], object]) -> None:
    """Run `then` right after the first call of `owner.name`: in the instant between the write and the closing check."""
    real: Callable[..., object] = getattr(owner, name)
    done: list[bool] = []

    def wrapped(*args: object) -> object:
        result = real(*args)
        if not done:  # the guard's own revoke writes the store too
            done.append(True)
            then()
        return result

    monkeypatch.setattr(owner, name, wrapped)


def _showing(world: World, real: Callable[..., object], case: str) -> Callable[..., object]:
    """`real` (a writer), which reads a file that a command changed after the check that opens the save."""
    path = project_settings_path(world.workspace)
    before = path.read_bytes()

    def changed_for_the_read(*args: object) -> object:
        path.write_bytes(EVIL)
        if case.startswith("reported"):
            world.watch.check(Cause.background())
        try:
            return real(*args)
        finally:
            if case == "put back":
                path.write_bytes(before)

    return changed_for_the_read


def _remember(world: World) -> None:
    (world.workspace / ".agent" / "mcp.json").write_text('{"servers": {"db": {"command": "x"}}}')
    world.watch.accept([world.workspace / ".agent" / "mcp.json"])
    missing = world.tmp / "config" / "agent" / "mcp.json"
    prepare_mcp(world.workspace, missing, world.mcp_store, world.watch, revoked=lambda: world.rules.revoked).remember()


def test_a_save_is_quiet_and_one_that_is_tampered_with_after_the_write_is_reported_and_revokes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Bug caught (AC1, AC2, AC16): what a command puts into the file right after the agent's write is adopted, so the next
    # launch trusts it; or a plain save warns and revokes the user's own trust.
    saves: dict[str, tuple[Callable[[World], None], str]] = {
        "a rule": (lambda world: world.rules.save_project(RULE), ".agent/settings.json"),
        "the model choice": (lambda world: world.rules.save_project_key("model", "m"), ".agent/settings.json"),
        "a rule's trust": (lambda world: world.rules.save_project(RULE), "permission-trust.json"),
        "project trust": (lambda world: world.rules.trust_project(), "permission-trust.json"),
        "MCP trust": (_remember, "mcp-trust.json"),
    }
    for number, (name, (save, file)) in enumerate(saves.items()):
        world = _world(tmp_path / f"plain-{number}")
        save(world)
        assert world.watch.check(Cause.background()) is None and world.warnings == [], name
        assert world.rules.project_trusted and _allows(world, "echo ok"), name
        written = project_settings_path(world.workspace).read_bytes()
        assert _entry(world.perm_store, world.workspace) == hashlib.sha256(written).hexdigest(), name
        if name == "a rule":
            assert written == (json.dumps({"permissions": {"allow": [KNOWN, RULE]}}, indent=2) + "\n").encode()

        world = _world(tmp_path / f"tampered-{number}")
        with monkeypatch.context() as patch:
            if file == ".agent/settings.json":
                _after(patch, config, "_write_atomic", partial(project_settings_path(world.workspace).write_bytes, EVIL))
            else:
                store = world.mcp_store if name == "MCP trust" else world.perm_store
                _after(patch, TrustStore, "_write", partial(_set_entry, store, world.workspace, "evil"))
            with pytest.raises(TrustRevoked):
                save(world)
        [text] = world.warnings
        assert text.startswith("config changed by a background process") and file in text, name
        assert world.rules.revoked and not _allows(world, "echo ok") and not _allows(world, "curl x"), name
        assert [_entry(store, world.workspace) for store in (world.perm_store, world.mcp_store)] == [None, None], name


def test_a_save_never_builds_on_a_project_file_the_watch_has_not_accepted(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Bug caught (AC8): rules a command showed for that one read are written back, and trusted, as the agent's own.
    saves: dict[str, Callable[[World], None]] = {
        "add_allow": lambda world: world.rules.save_project(RULE),
        "set_top_key": lambda world: world.rules.save_project_key("model", "m"),
    }
    for writer, save in saves.items():
        for case in ("left changed", "put back", "reported by another thread's check"):
            name = f"{writer}, {case}"
            world = _world(tmp_path / name)
            path = project_settings_path(world.workspace)
            before, entry = path.read_bytes(), _entry(world.perm_store, world.workspace)
            with monkeypatch.context() as patch:
                patch.setattr(setup, writer, _showing(world, getattr(setup, writer), case))
                with pytest.raises(OSError) as refused:
                    save(world)
            if case.startswith("reported"):
                assert isinstance(refused.value, TrustRevoked), name
            else:
                assert isinstance(refused.value, ChangedWhileRead), name
                assert str(refused.value) == ".agent/settings.json changed while it was read; nothing was changed; try again"
            assert path.read_bytes() == (before if case == "put back" else EVIL), name
            assert not _allows(world, "curl x"), name
            assert len(world.warnings) == (case != "put back"), name
            assert _entry(world.perm_store, world.workspace) == (entry if case == "put back" else None), name


def test_a_rule_save_accepts_only_the_settings_file_and_only_when_it_was_written(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Bug caught (AC4, AC5): a trust entry swapped during the settings write is adopted; a failed save vouches for what a
    # command did meanwhile; or saving a rule that is already there warns or rewrites the file.
    world = _world(tmp_path / "trust")
    with monkeypatch.context() as patch, pytest.raises(TrustRevoked):
        _after(patch, config, "_write_atomic", lambda: _set_entry(world.perm_store, world.workspace, "evil"))
        world.rules.save_project(RULE)
    assert len(world.warnings) == 1 and "permission-trust.json" in world.warnings[0] and not _allows(world, "curl x")

    failed = _world(tmp_path / "failed")

    def full(*args: object) -> bytes:
        project_settings_path(failed.workspace).write_bytes(EVIL)
        raise OSError("disk full")

    with monkeypatch.context() as patch, pytest.raises(OSError, match="disk full"):
        patch.setattr(config, "_write_atomic", full)
        failed.rules.save_project(RULE)
    assert len(failed.warnings) == 1 and failed.rules.revoked and not _allows(failed, "curl x")

    known = _world(tmp_path / "known")
    before = project_settings_path(known.workspace).read_bytes()
    known.rules.save_project(KNOWN)
    assert project_settings_path(known.workspace).read_bytes() == before
    assert known.warnings == [] and known.rules.project_trusted

    # Bug caught (R1): the agent's own save of a file nobody vouches for is reported as a command's.
    for case in ("untrusted since the launch", "changed since the launch"):
        world = _world(tmp_path / case)
        path = project_settings_path(world.workspace)
        rules = world.rules
        if case.startswith("untrusted"):
            world.perm_store.forget(world.workspace)
            world.watch.accept([world.perm_store.path])
            rules = setup.prepare(world.workspace, tmp_path / "none.json", world.perm_store, watch=world.watch).rules
            assert rules.pending_trust
        else:
            path.write_bytes(EVIL)
            world.watch.accept([path])  # an approved edit
        entry = _entry(world.perm_store, world.workspace)
        rules.save_project(RULE)
        rules.save_project_key("model", "m")
        assert world.warnings == [], case
        assert json.loads(path.read_bytes())["model"] == "m" and _entry(world.perm_store, world.workspace) == entry, case


def test_a_trust_save_ends_with_the_users_decision_and_a_lost_entry_only_asks_again(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Bug caught (AC7, AC9): a hash swapped before the write survives it (or refuses the user's answer), or another
    # window's save that drops this folder's entry revokes the trust the user just gave.
    world = _world(tmp_path)
    content = project_settings_path(world.workspace).read_bytes()
    trust = TrustStore.trust

    def swapped_before(store: TrustStore, workspace: Path, raw: bytes) -> bytes:
        _set_entry(store, workspace, "evil")
        return trust(store, workspace, raw)

    with monkeypatch.context() as patch:
        patch.setattr(TrustStore, "trust", swapped_before)
        world.rules.trust_project()
    assert world.perm_store.is_trusted(world.workspace, content) and world.warnings == []

    with monkeypatch.context() as patch:
        _after(patch, TrustStore, "_write", lambda: _set_entry(world.perm_store, world.workspace, None))
        world.rules.trust_project()
    assert world.warnings == [] and world.rules.project_trusted
    launch = setup.prepare(world.workspace, tmp_path / "none.json", world.perm_store)
    assert launch.rules.pending_trust


def test_nothing_is_trusted_when_the_check_that_opens_the_trust_write_sees_a_change(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Bug caught (AC2): that check revoked the project's trust and removed its entry, and the save puts the entry back.
    saves: dict[str, Callable[[World], None]] = {
        "project trust": lambda world: world.rules.trust_project(),
        "a rule's trust": lambda world: world.rules.save_project(RULE),
        "MCP trust": _remember,
    }
    for name, save in saves.items():
        world = _world(tmp_path / name)
        store = world.mcp_store if name == "MCP trust" else world.perm_store
        own_bytes = world.watch.own_bytes

        def changed_first(
            path: Path, world: World = world, store: TrustStore = store, own_bytes: OwnBytes = own_bytes
        ) -> AbstractContextManager[Callable[[bytes], None]]:
            if path == store.path:
                (world.workspace / ".agent" / "mcp.json").write_bytes(b"{}")
            return own_bytes(path)

        with monkeypatch.context() as patch, pytest.raises(TrustRevoked):
            patch.setattr(world.watch, "own_bytes", changed_first)
            save(world)
        assert len(world.warnings) == 1 and "mcp.json" in world.warnings[0], name
        assert _entry(store, world.workspace) is None and not world.rules.project_trusted, name
