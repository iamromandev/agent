"""Plugin trust hooks: `trust_needs` (prompt items and evidence), the gates a plugin reads, and `trust_withdraw`."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Any

import pytest
from sdk.plugins import PluginContext, TrustItems, TrustNeeds
from src.mcp.trust import TrustStore, trust_store_path
from src.permissions.config import project_settings_path
from src.plugins import discover, trust_contributions
from src.runtime import Runtime, build_runtime
from src.testing.fakes import FakeCatalog, ScriptedProvider

from tests.permissions.test_plugin_trust_setup import _rec
from tests.test_plugins import Fake, ep, load

ITEMS = TrustItems(("widget a",), ("widget", "widgets"), "widgets", "H", "F")
GLOBAL_ITEMS = TrustItems(("widget g",), ("widget", "widgets"), "widgets")


class Trusty(Fake):
    """A plugin with the trust hooks; records the context it was given and what it was asked."""

    def __init__(
        self,
        name: str,
        needs: TrustNeeds | Exception | None = None,
        *,
        withdraw: str | Exception | None = None,
    ) -> None:
        super().__init__(name, [f"{name}_tool"])
        self.needs = needs
        self.withdraw = withdraw
        self.ctx: PluginContext | None = None
        self.asked: list[Any] = []
        self.withdrawn: list[str] = []

    def tools(self, ctx: PluginContext):
        self.ctx = ctx
        return super().tools(ctx)

    def trust_needs(self, global_data: Any, project_data: Any, workspace: Path) -> TrustNeeds | None:
        self.asked.append((global_data, project_data, workspace))
        if isinstance(self.needs, Exception):
            raise self.needs
        return self.needs

    def trust_withdraw(self, source: str) -> str | None:
        self.withdrawn.append(source)
        if isinstance(self.withdraw, Exception):
            raise self.withdraw
        return self.withdraw


def _contrib(found, off=frozenset(), g=None, p=None, root=Path("/ws")):
    return trust_contributions(found, g, p, root, off)


def test_contributions_come_in_name_order_and_skip_silent_off_and_plain_plugins(tmp_path: Path) -> None:
    b = Trusty("b", TrustNeeds(ITEMS, None, b"B"))
    a = Trusty("a", TrustNeeds(None, GLOBAL_ITEMS, b"A"))
    silent = Trusty("silent", None)
    off = Trusty("off", TrustNeeds(ITEMS))
    found = discover([ep("b", b), ep("silent", silent), ep("off", off), ep("plain", Fake("plain")), ep("a", a)])

    contributions, failed, warnings = _contrib(found, off=frozenset({"off"}), g={"x": 1}, p={"y": 2})

    assert [name for name, _ in contributions] == ["a", "b"]
    assert contributions[0][1].evidence == b"A" and failed == {} and warnings == []
    assert off.asked == []  # a switched-off plugin is never asked
    assert a.asked == [({"x": 1}, {"y": 2}, Path("/ws"))]


def test_a_trust_needs_that_raises_or_answers_wrongly_counts_as_failed_with_one_warning() -> None:
    boom = Trusty("boom", RuntimeError("bad\x1bx"))
    wrong = Trusty("wrong", "not needs")  # ty: ignore[invalid-argument-type]
    fine = Trusty("fine", TrustNeeds(ITEMS))

    contributions, failed, warnings = _contrib(discover([ep("boom", boom), ep("wrong", wrong), ep("fine", fine)]))

    assert [n for n, _ in contributions] == ["fine"]
    assert set(failed) == {"boom", "wrong"} and failed["boom"] == "RuntimeError: bad\x1bx"
    assert warnings[0] == "plugin boom failed: RuntimeError: bad\\x1bx"
    assert warnings[1].startswith("plugin wrong failed: TypeError")


BAD_NEEDS = [
    TrustNeeds(project={"lines": ("x",)}),  # ty: ignore[invalid-argument-type]
    TrustNeeds(project=TrustItems(["widget a"], ("widget", "widgets"), "widgets")),  # ty: ignore[invalid-argument-type]
    TrustNeeds(project=TrustItems((1,), ("widget", "widgets"), "widgets")),  # ty: ignore[invalid-argument-type]
    TrustNeeds(project=TrustItems(("a",), "widgets", "widgets")),  # ty: ignore[invalid-argument-type]
    TrustNeeds(project=TrustItems(("a",), ("widget", 2), "widgets")),  # ty: ignore[invalid-argument-type]
    TrustNeeds(project=TrustItems(("a",), ("widget", "widgets"), None)),  # ty: ignore[invalid-argument-type]
    TrustNeeds(project=TrustItems(("a",), ("widget", "widgets"), "w", header=3)),  # ty: ignore[invalid-argument-type]
    TrustNeeds(project=TrustItems(("a",), ("widget", "widgets"), "w", footer=b"f")),  # ty: ignore[invalid-argument-type]
    TrustNeeds(global_items="x"),  # ty: ignore[invalid-argument-type]
    TrustNeeds(evidence="abc"),  # ty: ignore[invalid-argument-type]
    TrustNeeds(project=TrustItems(("a\x1b[31m",), ("widget", "widgets"), "widgets")),  # raw escape: not escaped by the plugin
    TrustNeeds(global_items=TrustItems(("a\u202eb",), ("widget", "widgets"), "widgets")),
    TrustNeeds(project=TrustItems(("a   b",), ("widget", "widgets"), "widgets")),  # a run of 3+ spaces is not `visible`-safe
]


@pytest.mark.parametrize("needs", BAD_NEEDS)
def test_malformed_or_unescaped_trust_needs_fail_the_plugin_not_the_launch(needs: TrustNeeds) -> None:
    # Bug caught: a malformed answer crashing build_runtime, or plugin text with escapes reaching the prompt raw.
    contributions, failed, warnings = _contrib(discover([ep("bad", Trusty("bad", needs))]))

    assert contributions == [] and set(failed) == {"bad"} and len(warnings) == 1


def test_header_footer_noun_and_plural_are_escaped_by_the_engine() -> None:
    items = TrustItems(("widget a",), ("wid\x1bget", "widgets\u202e"), "wid\x1b[0mgets", "H\x1b[31m", "F\u202e")
    contributions, failed, _ = _contrib(discover([ep("w", Trusty("w", TrustNeeds(items)))]))

    got = contributions[0][1].project
    assert failed == {} and got is not None
    assert got.lines == ("widget a",) and got.noun == ("wid\\x1bget", "widgets\\u202e")
    assert (got.plural, got.header, got.footer) == ("wid\\x1b[0mgets", "H\\x1b[31m", "F\\u202e")


def test_a_well_formed_answer_passes_unchanged() -> None:
    needs = TrustNeeds(ITEMS, GLOBAL_ITEMS, b"EV")
    contributions, failed, _ = _contrib(discover([ep("w", Trusty("w", needs))]))
    assert contributions == [("w", needs)] and failed == {}


def test_trust_withdraw_from_another_thread_reaches_the_plugin() -> None:
    import threading

    seen: list[int] = []

    class Threaded(Trusty):
        def trust_withdraw(self, source: str) -> str | None:
            seen.append(threading.get_ident())
            return super().trust_withdraw(source)

    plugin = Threaded("a", withdraw="stopped")
    plugins = load(Path("/tmp"), [ep("a", plugin)])
    out: list[Any] = []

    thread = threading.Thread(target=lambda: out.append(plugins.trust_withdraw(True, True)))
    thread.start()
    thread.join()

    assert out == [(["stopped", "stopped"], [])] and seen and seen[0] != threading.get_ident()


def test_loaded_plugins_hold_their_items_plurals_and_withdraw_texts(tmp_path: Path) -> None:
    a = Trusty("a", TrustNeeds(ITEMS, GLOBAL_ITEMS), withdraw="a stopped")
    b = Trusty("b", TrustNeeds(None, None), withdraw=None)
    c = Trusty("c", withdraw=RuntimeError("x"))
    found = discover([ep("a", a), ep("b", b), ep("c", c)])
    contributions, _, _ = _contrib(found)
    import dataclasses

    plugins = dataclasses.replace(load(tmp_path, [ep("a", a), ep("b", b), ep("c", c)]), trust=tuple(contributions))

    assert plugins.trust_items("project") == [ITEMS]
    assert plugins.trust_items("global") == [GLOBAL_ITEMS]
    assert plugins.trust_withdraw(True, False) == (["a stopped"], ["could not stop plugin c (RuntimeError)"])
    assert a.withdrawn == ["project"] and c.withdrawn == ["project"]
    texts, _ = plugins.trust_withdraw(False, True)
    assert texts == ["a stopped"] and a.withdrawn == ["project", "global"]
    assert plugins.trust_withdraw(False, False) == ([], [])


# --- the runtime ---------------------------------------------------------------------------------------------------


@pytest.fixture(autouse=True)
def _env(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "cfg"))
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path / "data"))
    from src.config.settings import get_settings

    get_settings.cache_clear()


@pytest.fixture
def ws(tmp_path: Path) -> Path:
    root = tmp_path / "ws"
    (root / ".agent").mkdir(parents=True)
    return root.resolve()


def _build(ws: Path, plugin: Trusty, **kwargs: Any) -> Runtime:
    rt = build_runtime(
        ws,
        set(),
        terminals=False,
        provider=ScriptedProvider([]),
        catalog=FakeCatalog([]),
        plugins_found=discover([ep(plugin.name, plugin)]),
        **kwargs,
    )
    asyncio.run(rt.close())
    return rt


def test_a_plugins_project_items_wait_for_trust_and_its_gates_follow_the_rules(ws: Path) -> None:
    raw = json.dumps({"widgets": True}).encode()
    project_settings_path(ws).write_bytes(raw)
    plugin = Trusty("w", TrustNeeds(ITEMS, GLOBAL_ITEMS, b"EV"))

    rt = _build(ws, plugin, images=True)

    assert plugin.ctx is not None
    assert not rt.permissions.rules.project_trusted and plugin.ctx.project_trusted() is False
    assert plugin.ctx.global_active() is True
    assert rt.plugins.trust_items("project") == [ITEMS]
    rt.permissions.rules.trust_project()
    assert plugin.ctx.project_trusted() is True
    assert TrustStore(trust_store_path(name="permission-trust.json")).is_trusted(ws, raw + _rec("w", ("widget a",), b"EV"))
    rt.permissions.rules.revoke_project()
    assert plugin.ctx.project_trusted() is False
    rt.permissions.rules.disable_global()
    assert plugin.ctx.global_active() is False


def test_a_plugin_whose_trust_needs_raises_is_not_loaded(ws: Path) -> None:
    plugin = Trusty("w", RuntimeError("boom"))

    rt = _build(ws, plugin, images=True)

    assert plugin.ctx is None and rt.plugins.tools == ()
    assert [(r.name, r.state) for r in rt.plugins.rows] == [("w", "failed: RuntimeError: boom")]
    assert rt.plugins.warnings.count("plugin w failed: RuntimeError: boom") == 1


def test_the_daemon_hashes_the_plugin_evidence_but_loads_nothing(ws: Path) -> None:
    raw = json.dumps({"permissions": {"allow": ["bash(ls)"]}}).encode()
    project_settings_path(ws).write_bytes(raw)
    TrustStore(trust_store_path(name="permission-trust.json")).trust(ws, raw + _rec("w", ("widget a",), b"EV"))
    plugin = Trusty("w", TrustNeeds(ITEMS, GLOBAL_ITEMS, b"EV"))

    daemon = _build(ws, plugin, images=False, plugin_evidence=True)
    plain = _build(ws, Trusty("w", TrustNeeds(ITEMS, GLOBAL_ITEMS, b"EV")), images=False)

    assert daemon.permissions.rules.project_trusted  # the same bytes the app hashes
    assert not plain.permissions.rules.project_trusted  # without the flag the evidence is not part of them
    assert plugin.ctx is None and daemon.plugins.tools == () and daemon.plugins.trust_items("project") == []
    assert plugin.asked and not daemon.permissions.rules.pending_trust  # trusted, so nothing waits


def test_the_daemon_keeps_the_full_contributions_and_needs_trust_like_the_app(ws: Path) -> None:
    # Bug caught: the daemon dropping plugin items, so its prompt hides what the stored hash covers.
    project_settings_path(ws).write_bytes(json.dumps({"widgets": True}).encode())
    needs = TrustNeeds(ITEMS, GLOBAL_ITEMS, b"EV")

    daemon = _build(ws, Trusty("w", needs), images=False, plugin_evidence=True)
    app = _build(ws, Trusty("w", needs), images=True)

    assert daemon.permissions.plugin_trust == (("w", needs),) == app.permissions.plugin_trust
    assert daemon.permissions.rules.pending_trust and app.permissions.rules.pending_trust
    assert daemon.plugins.tools == () and daemon.plugins.active == ()  # still nothing loaded
