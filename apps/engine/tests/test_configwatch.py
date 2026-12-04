"""The config watch: a stat-first fingerprint of the agent's own files and the baseline logic around it."""

from __future__ import annotations

import json
import os
from pathlib import Path

import pytest
from src import configwatch
from src.configwatch import (
    Cause,
    Change,
    ConfigWatch,
    WatchedSet,
)


@pytest.fixture
def env(tmp_path: Path) -> dict[str, str]:
    return {"XDG_CONFIG_HOME": str(tmp_path / "config"), "XDG_DATA_HOME": str(tmp_path / "data")}


@pytest.fixture
def ws(tmp_path: Path) -> Path:
    root = tmp_path / "ws"
    (root / ".agent").mkdir(parents=True)
    return root


def _watch(ws: Path, env: dict[str, str], tmp_path: Path) -> tuple[ConfigWatch, list[Change]]:
    seen: list[Change] = []
    watched = WatchedSet.for_run(ws, env, tmp_path / "home")
    return ConfigWatch(watched, seen.append), seen


def test_a_trust_store_or_marker_change_has_its_own_area(ws: Path, env: dict[str, str], tmp_path: Path) -> None:
    data = tmp_path / "data" / "agent"
    data.mkdir(parents=True)
    watch, seen = _watch(ws, env, tmp_path)

    (data / "permission-trust.json").write_text(json.dumps({str(ws): "abc"}))
    (data / "config-changed.json").write_text("{}")
    watch.check(Cause.background())

    assert seen[0].areas == frozenset({"trust", "marker"})


def _store(tmp_path: Path) -> Path:
    data = tmp_path / "data" / "agent"
    data.mkdir(parents=True, exist_ok=True)
    return data / "permission-trust.json"


def test_for_run_also_watches_both_workflow_folders(ws: Path, env: dict[str, str], tmp_path: Path) -> None:
    roots = set(WatchedSet.for_run(ws, env, tmp_path / "home").roots)

    assert (ws / ".agent" / "workflows", "project", True) in roots
    assert (tmp_path / "config" / "agent" / "workflows", "global", True) in roots


def test_past_the_hash_budget_a_file_whose_stat_changed_counts_as_changed(
    ws: Path, env: dict[str, str], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    commands = ws / ".agent" / "commands"
    commands.mkdir()
    for name in ("a.md", "b.md"):
        (commands / name).write_text("x" * 100)
    watch, _ = _watch(ws, env, tmp_path)
    monkeypatch.setattr(configwatch, "MAX_CHECK_HASH_BYTES", 150)

    for name in ("a.md", "b.md"):
        os.utime(commands / name, ns=(5, 5))  # same bytes: only the stat moved
    change = watch.check(Cause.background())

    assert change is not None and len(change.paths) == 1  # one was hashed (same bytes), the other could not be


# --- the MCP OAuth store: only the entries of this workspace's servers count ---


# --- plugin folders ----------------------------------------------------------------------------------------------


def test_plugin_folder_baseline_is_quiet_and_a_write_is_a_plugin_change(ws: Path, env: dict[str, str], tmp_path: Path) -> None:
    folder = tmp_path / "plug"
    folder.mkdir()
    (folder / "a.md").write_text("one")
    watch, seen = _watch(ws, env, tmp_path)

    assert watch.add_roots("p", [folder]) == []
    assert watch.check(Cause.background()) is None  # the baseline was taken at registration

    (folder / "a.md").write_text("two")
    change = watch.check(Cause.background())

    assert change is not None and change.areas == frozenset({"plugin"}) and seen == [change]
    assert watch.watched.owners == {folder: "p"}


def test_plugin_own_write_is_accepted_silently(ws: Path, env: dict[str, str], tmp_path: Path) -> None:
    folder = tmp_path / "plug"
    watch, seen = _watch(ws, env, tmp_path)
    watch.add_roots("p", [folder])  # the folder does not exist yet

    with watch.own_write([folder / "a.md"]):
        folder.mkdir()
        (folder / "a.md").write_text("x")

    assert seen == []


def test_overlapping_plugin_folder_is_refused(ws: Path, env: dict[str, str], tmp_path: Path) -> None:
    # Bug caught: a plugin folder inside (or around) the agent's config being watched under the plugin area, which
    # would hide project/global changes from the trust reaction.
    watch, _ = _watch(ws, env, tmp_path)
    inside = ws / ".agent" / "skills" / "mine"
    around = ws / ".agent"

    warnings = watch.add_roots("p", [inside, around])

    assert len(warnings) == 2 and all(w.startswith("plugin p: watched folder ") and w.endswith("overlaps the agent's config; not watched") for w in warnings)
    assert watch.watched.owners == {}


def test_add_roots_keeps_the_oauth_url_list(ws: Path, env: dict[str, str], tmp_path: Path) -> None:
    # Bug caught: the runtime fills `oauth_urls` in place; a rebuilt list would silently drop later additions.
    watch, _ = _watch(ws, env, tmp_path)
    urls = watch.watched.oauth_urls
    watch.add_roots("p", [tmp_path / "plug"])
    assert watch.watched.oauth_urls is urls
    assert watch.watches(tmp_path / "plug" / "x")


def test_relative_folder_is_refused(ws: Path, env: dict[str, str], tmp_path: Path) -> None:
    watch, _ = _watch(ws, env, tmp_path)
    assert watch.add_roots("p", [Path("rel/dir")]) == ["plugin p: watched folder rel/dir is not absolute; not watched"]
    assert watch.watched.owners == {}


def test_overlap_ignores_case_and_the_firmlink_spelling(ws: Path, env: dict[str, str], tmp_path: Path) -> None:
    # Bug caught: another spelling of the agent's own config slipping in as a plugin folder (APFS is case-insensitive).
    from sdk.guardrails.paths import STRIP_FIRMLINK

    watch, _ = _watch(ws, env, tmp_path)
    skills = ws / ".agent" / "skills"
    spellings = [Path(str(skills).upper())]
    if STRIP_FIRMLINK:
        spellings.append(Path("/System/Volumes/Data" + str(skills)))
    warnings = watch.add_roots("p", spellings)
    assert len(warnings) == len(spellings) and all("overlaps the agent's config" in w for w in warnings)
    assert watch.watched.owners == {}


def test_two_plugins_may_not_watch_overlapping_folders(ws: Path, env: dict[str, str], tmp_path: Path) -> None:
    watch, _ = _watch(ws, env, tmp_path)
    assert watch.add_roots("one", [tmp_path / "shared"]) == []
    [w] = watch.add_roots("two", [tmp_path / "shared" / "sub"])
    assert w.startswith("plugin two: watched folder ") and w.endswith("overlaps plugin one's; not watched")
    assert watch.watched.owners == {tmp_path / "shared": "one"}


def test_add_roots_races_with_checks_without_a_false_change(ws: Path, env: dict[str, str], tmp_path: Path) -> None:
    # Bug caught: a check seeing the new root before its baseline was merged would report it as a change.
    import threading

    watch, seen = _watch(ws, env, tmp_path)
    folders = []
    for i in range(30):
        folder = tmp_path / f"plug{i}"
        folder.mkdir()
        (folder / "f").write_text("x")
        folders.append(folder)
    stop = threading.Event()
    errors: list[BaseException] = []

    def checker() -> None:
        try:
            while not stop.is_set():
                watch.check(Cause.background())
        except BaseException as exc:
            errors.append(exc)

    t = threading.Thread(target=checker)
    t.start()
    for i, folder in enumerate(folders):
        watch.add_roots(f"p{i}", [folder])
    stop.set()
    t.join()
    assert errors == [] and seen == []
