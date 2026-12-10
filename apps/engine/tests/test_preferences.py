"""`save_theme`: the global settings write is the agent's own, so the config watch does not react to it."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from src.configwatch import Cause, Change, ConfigWatch, WatchedSet
from src.preferences import save_theme


def _env(tmp_path: Path) -> dict[str, str]:
    return {"XDG_CONFIG_HOME": str(tmp_path / "config"), "XDG_DATA_HOME": str(tmp_path / "data")}


def _setup(tmp_path: Path) -> tuple[ConfigWatch, list[Change], Path]:
    ws = tmp_path / "ws"
    (ws / ".agent").mkdir(parents=True)
    path = tmp_path / "config" / "agent" / "settings.json"
    path.parent.mkdir(parents=True)
    path.write_text(json.dumps({"permissions": {"allow": ["read"]}}))
    seen: list[Change] = []
    watch = ConfigWatch(WatchedSet.for_run(ws, _env(tmp_path), tmp_path / "home"), seen.append)
    return watch, seen, path


def _other_instance(tmp_path: Path) -> tuple[ConfigWatch, list[Change]]:
    """Another agent process over the same global config, in another folder (or a --shared daemon)."""
    other = tmp_path / "other"
    other.mkdir(exist_ok=True)
    seen: list[Change] = []
    return ConfigWatch(WatchedSet.for_run(other, _env(tmp_path), tmp_path / "home"), seen.append), seen


def test_the_save_is_not_reported_but_a_foreign_write_is(tmp_path: Path) -> None:
    # Bug caught: the save is a background change: global rules and hooks switch off and the marker is written.
    watch, seen, path = _setup(tmp_path)

    save_theme("nord", watch=watch, path=path)
    watch.check(Cause.background())

    assert seen == []
    assert json.loads(path.read_text()) == {"permissions": {"allow": ["read"]}, "tui": {"theme": "nord"}}
    path.write_text("{}")  # a foreign write to the same file is still seen
    watch.check(Cause.background())
    assert len(seen) == 1


@pytest.mark.parametrize("linked", [False, True])
def test_another_instance_does_not_see_the_save(tmp_path: Path, linked: bool) -> None:
    # Bug caught: a /theme save in one agent is a background change to every other running agent's watch, which
    # switches off its global rules and hooks and writes the marker (R18). Linked: the canonical hash must also
    # apply to a dotfile symlink's target, which the global area follows.
    watch, _, path = _setup(tmp_path)
    if linked:
        target = tmp_path / "dotfiles" / "settings.json"
        target.parent.mkdir()
        path.rename(target)
        path.symlink_to(target)
    other, seen = _other_instance(tmp_path)

    save_theme("nord", watch=watch, path=path)
    other.check(Cause.background())

    assert seen == []
    assert json.loads(path.read_text())["tui"] == {"theme": "nord"}


def test_another_instance_still_sees_a_change_beside_the_tui_key(tmp_path: Path) -> None:
    # Bug caught: the canonical hash drops more than `tui` (or the whole file), so a new allow rule goes unseen.
    _, _, path = _setup(tmp_path)
    other, seen = _other_instance(tmp_path)

    path.write_text(json.dumps({"permissions": {"allow": ["read", "bash"]}, "tui": {"theme": "nord"}}))
    other.check(Cause.background())

    assert len(seen) == 1


def test_a_file_that_is_not_json_is_compared_by_its_bytes(tmp_path: Path) -> None:
    # Bug caught: a file that does not parse hashes to one constant, so any later edit of it is not seen.
    _, _, path = _setup(tmp_path)
    path.write_text("{not json")
    other, seen = _other_instance(tmp_path)

    path.write_text("{not json either")
    other.check(Cause.background())

    assert len(seen) == 1


@pytest.mark.parametrize("name", ["", "a b", "x" * 65, "a/b", "[red]"])
def test_a_bad_name_is_refused_and_nothing_is_written(tmp_path: Path, name: str) -> None:
    # Bug caught: an arbitrary string from a client is written into the user's settings.
    watch, _, path = _setup(tmp_path)
    before = path.read_bytes()

    with pytest.raises(ValueError):
        save_theme(name, watch=watch, path=path)

    assert path.read_bytes() == before
