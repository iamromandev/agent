"""`/effort` in the app `agent` starts, with a loopback server that stands for the providers. `openrouter` counts as
OpenRouter here whatever its address."""

from __future__ import annotations

from collections.abc import AsyncGenerator, Callable
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import pytest
from engine.commands.builtins import BUILTINS
from engine.provider.effort import ListedEfforts
from engine.testing.daemon import data_home, serve
from engine.testing.fakes import Gate
from textual.containers import Vertical
from textual.pilot import Pilot
from textual.widgets import OptionList

from src.ui.app import HELP, AgentApp
from src.ui.remote import RemotePort
from src.ui.widgets.chat_input import ChatInput
from tests.ui.conftest import reached, screen_text, settled, until
from tests.ui.test_connect import Launch, Provider, _port_one, idle, launch, notices, provider, rows, said, send, shown

__all__ = ["_port_one", "data_home", "launch", "provider", "serve"]

LEVELS = ["max", "xhigh", "high", "medium", "low"]
SEVEN = [*LEVELS, "minimal", "none"]
A = "openrouter/a/claude"
CACHE = "the next request may cost more, because the prompt cache can be lost"
UNSAID = "didn't say which levels this model accepts"


def _model(name: str, **reasoning: Any) -> dict[str, Any]:
    return {"id": name, "context_length": 200_000, **({"reasoning": reasoning} if reasoning else {})}


MODELS = [
    _model("a/claude", supported_efforts=LEVELS, default_effort="medium"),
    _model("b/all", supported_efforts=None, mandatory=True, default_effort="turbo"),
    _model("c/none"),
    _model("d/[red]x", supported_efforts=["[bold]low[/]", "low\x1b[31m", "high"]),
]


@pytest.fixture
def start(launch: Launch, provider: Provider, monkeypatch: pytest.MonkeyPatch) -> Callable[..., Any]:
    """The app on `model`, with `effort` as the settings' level of `a/claude` and `c/none`."""
    monkeypatch.setattr("engine.provider.openai.is_openrouter", lambda spec: spec.name == "openrouter")
    provider.replies["/v1/models"] = (200, {"data": MODELS})
    provider.chat = ["ok"] * 50

    @asynccontextmanager
    async def run(model: str = A, effort: str | None = None) -> AsyncGenerator[tuple[AgentApp, Pilot]]:
        monkeypatch.setenv("AGENT_MODEL", model)
        own = {"baseURL": provider.url, "models": {name: {"effort": effort} for name in ("a/claude", "c/none")} if effort is not None else {}}
        app = await launch({"providers": {"openrouter": own, "plain": {"baseURL": provider.url}}})
        async with app.run_test(size=(80, 24)) as pilot:
            await idle(pilot, app)
            yield app, pilot

    return run


async def _say(pilot: Pilot, app: AgentApp, text: str) -> str:
    """Send `text`, wait until all of it is done, and return the notices it made."""
    before = len(notices(app))
    app.query_one(ChatInput).load_text("")
    await send(pilot, text)
    await settled(app)
    await pilot.pause()
    return notices(app)[before:]


async def _asked(pilot: Pilot, app: AgentApp, provider: Provider, text: str = "hi") -> dict[str, Any]:
    """What the request of one turn asks for in the way of effort."""
    await _say(pilot, app, text)
    path, _, body = provider.requests[-1]
    assert path == "/v1/chat/completions"
    return {key: value for key, value in body.items() if key.startswith("reasoning")}


async def _open(pilot: Pilot, app: AgentApp) -> list[str]:
    app.query_one(ChatInput).load_text("")
    await send(pilot, "/effort")
    await shown(pilot, "EffortPicker")
    return rows(app)


async def _pick(pilot: Pilot, app: AgentApp, row: int) -> str:
    before = len(notices(app))
    app.screen.query_one(OptionList).highlighted = row
    await pilot.press("enter")
    await idle(pilot, app)
    await settled(app)
    return " ".join(notices(app)[before:].split()).partition(" ")[2]  # without the icon


async def test_a_level_is_picked_or_typed_and_default_goes_back(start: Callable[..., Any], provider: Provider) -> None:
    # Bug caught (AC14, AC17, AC18, AC21): a level that the model doesn't take is offered or taken, the wrong row is marked,
    # Esc or a wrong level changes something, `default` passes for a cancel, or the notice warns about a cache of nothing.
    async with start(effort="high") as (app, pilot):
        listed = await _open(pilot, app)
        assert listed == ["  default (settings: high)", *(f"{'*' if level == 'high' else ' '} {level}" for level in LEVELS)]
        await until(pilot, lambda: f"Effort of {A} (Enter" in screen_text(app))
        assert UNSAID not in screen_text(app) and app.screen.query_one(OptionList).highlighted == 3
        assert await _pick(pilot, app, 5) == f"Effort low for {A} until you quit"
        assert await _asked(pilot, app, provider) == {"reasoning": {"effort": "low"}}

        assert "* low" in await _open(pilot, app)
        app.screen.query_one(OptionList).highlighted = 0
        await pilot.press("escape")
        await idle(pilot, app)
        assert "Already using effort low" in await _say(pilot, app, "/effort LOW")
        for wrong in ("turbo", "minimal", "[red]x\x1b[31m"):
            refused = await _say(pilot, app, f"/effort {wrong}")
            assert "choose max, xhigh, high, medium, low or default" in refused and "\x1b" not in refused, wrong
        assert await _asked(pilot, app, provider) == {"reasoning": {"effort": "low"}}

        await _open(pilot, app)
        assert await _pick(pilot, app, 0) == f"Effort default (settings: high) for {A} until you quit; {CACHE}"
        assert await _asked(pilot, app, provider) == {"reasoning": {"effort": "high"}}
        for same in ("default", "high"):
            assert "Already using effort" in await _say(pilot, app, f"/effort {same}")
        assert CACHE in await _say(pilot, app, "/effort Max")
        assert await _asked(pilot, app, provider) == {"reasoning": {"effort": "max"}}


async def test_the_choice_stays_with_its_model_until_the_app_quits_and_is_saved_nowhere(
    start: Callable[..., Any], provider: Provider, tmp_path_factory: pytest.TempPathFactory
) -> None:
    # Bug caught (AC20, R18): another model gets the level, a switch back or `/new` loses it, or it is written to a file and
    # the next start still has it.
    def files() -> dict[Path, bytes]:
        found = (path for path in tmp_path_factory.getbasetemp().rglob("*") if path.is_file() and path.name != "prompts.history")
        return {path: path.read_bytes() for path in found}

    low = {"reasoning": {"effort": "low"}}
    async with start() as (app, pilot):
        await _asked(pilot, app, provider)
        before = files()
        assert "Effort low" in await _say(pilot, app, "/effort low")
        assert before and files() == before
        assert await _asked(pilot, app, provider) == low
        await _say(pilot, app, "/model openrouter/b/all")
        assert await _asked(pilot, app, provider) == {}
        await _say(pilot, app, f"/model {A}")
        assert await _asked(pilot, app, provider) == low
        await _say(pilot, app, "/new")
        assert CACHE not in await _say(pilot, app, "/effort high")  # an empty session has no cache to lose
        assert await _asked(pilot, app, provider) == {"reasoning": {"effort": "high"}}
    async with start() as (app, pilot):
        assert await _asked(pilot, app, provider) == {}


async def test_what_is_offered_follows_what_the_provider_says(start: Callable[..., Any], provider: Provider) -> None:
    # Bug caught (AC15, AC16, NFR5): `none` for a model that must think, a list for one without the setting, no list when
    # the provider is silent, no word that the levels are a guess, or a server's text drawn as markup or taken as a level.
    async with start("openrouter/b/all") as (app, pilot):
        assert await _open(pilot, app) == ["* default", *(f"  {level}" for level in SEVEN[:-1])]
        await pilot.press("escape")
        await idle(pilot, app)
        assert "choose max," in await _say(pilot, app, "/effort none")

        await _say(pilot, app, "/model openrouter/d/[red]x")
        assert await _open(pilot, app) == ["* default", "  high"]
        await until(pilot, lambda: "Effort of openrouter/d/[red]x (Enter" in screen_text(app))
        assert "Effort high for openrouter/d/[red]x until" in await _pick(pilot, app, 1)

        await _say(pilot, app, "/model openrouter/c/none")
        for command in ("/effort", "/effort high"):
            assert "openrouter/c/none has no effort setting" in " ".join((await _say(pilot, app, command)).split())
        assert len(app.screen_stack) == 1 and await _asked(pilot, app, provider) == {}

        await _say(pilot, app, "/model plain/m")  # it isn't listed: nothing is switched
        await _say(pilot, app, "/model plain/a/claude")
        assert await _open(pilot, app) == ["* default", *(f"  {level}" for level in SEVEN)]
        await until(pilot, lambda: UNSAID in screen_text(app))
        box = app.screen.query_one(Vertical)
        for part in box.query("*"):
            assert part.region.height > 0 and box.content_region.contains_region(part.region), part
        await _pick(pilot, app, 6)
        assert await _asked(pilot, app, provider) == {"reasoning_effort": "minimal"}


async def test_a_model_without_the_setting_says_that_the_settings_level_is_still_sent(
    start: Callable[..., Any], provider: Provider
) -> None:
    # Bug caught (R14 and its edge case): `/effort` says that there is no such setting while every request carries one.
    async with start("openrouter/c/none", effort="high") as (app, pilot):
        for command in ("/effort", "/effort low"):
            said = " ".join((await _say(pilot, app, command)).split())
            assert "openrouter/c/none has no effort setting, but effort high from the settings is still sent" in said
        assert await _asked(pilot, app, provider) == {"reasoning": {"effort": "high"}}


async def test_a_choice_made_while_the_list_could_not_be_read_can_be_taken_back(
    start: Callable[..., Any], provider: Provider
) -> None:
    # Bug caught (AC16, R14): the command fails with the list, or the level that the server then refuses is hidden, or can't
    # be taken back, once the list says that the model has no such setting.
    async with start("openrouter/c/none") as (app, pilot):
        app.catalog._catalogs["openrouter"]._keep_for = 0.0  # type: ignore[union-attr]
        provider.replies["/v1/models"] = (500, {})
        assert [row[2:] for row in await _open(pilot, app)] == ["default", *SEVEN]
        await _pick(pilot, app, 7)
        assert await _asked(pilot, app, provider) == {"reasoning": {"effort": "none"}}
        provider.replies["/v1/models"] = (200, {"data": MODELS})
        assert await _open(pilot, app) == ["  default"]
        await until(pilot, lambda: "In use: none, which this model doesn't list" in screen_text(app))
        await _pick(pilot, app, 0)
        assert await _asked(pilot, app, provider) == {}
        assert "has no effort setting" in await _say(pilot, app, "/effort")


async def test_nothing_opens_or_changes_when_something_else_came_up_while_the_list_loaded(
    start: Callable[..., Any], provider: Provider, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Bug caught (AC22, R20, R21): the list opens over another dialog or during a turn, a level lands on a model that was
    # switched to meanwhile, two lists open, or Esc doesn't stop the wait.
    async with start() as (app, pilot):
        gate = Gate()

        async def slow(name: str) -> ListedEfforts:
            gate.reached.set()
            await gate.release.wait()
            return ListedEfforts(("high", "low"), None)

        monkeypatch.setattr(app.catalog, "efforts", slow)

        async def loading(command: str) -> None:
            nonlocal gate
            gate = Gate()
            app.query_one(ChatInput).load_text("")
            await send(pilot, command)
            await reached(gate)

        async def ended(text: str, count: int = 1) -> None:
            gate.release.set()
            await settled(app)
            await pilot.pause()
            assert notices(app).count(text) == count, notices(app)
            assert app.provider.effort() == (None, None)  # type: ignore[union-attr]

        await loading("/effort")
        await send(pilot, "/effort low")
        await said(pilot, app, "The effort list is already open or loading")
        await send(pilot, "/editor")
        await said(pilot, app, "Another dialog is open; open the editor again after closing it")
        app.query_one(ChatInput).load_text("")
        await pilot.press("escape")
        await settled(app)
        assert len(app.screen_stack) == 1

        for count, command in enumerate(("/effort", "/effort low"), 1):
            await loading(command)
            await send(pilot, "/usage")
            await until(pilot, lambda: type(app.screen).__name__ == "UsageScreen")
            await ended("Another dialog is open; run /effort again after closing it", count)
            assert [type(screen).__name__ for screen in app.screen_stack[1:]] == ["UsageScreen"]
            await pilot.press("escape")
            await idle(pilot, app)

            await loading(command)
            with app.host.hold_claim_for_test("switch"):
                await ended("busy — a session is loading", count)

            await loading(command)
            await send(pilot, f"/model {'openrouter/b/all' if app.port.model == A else A}")
            await until(pilot, lambda count=count: app.port.model == (A if count == 2 else "openrouter/b/all"))
            await ended("the model changed meanwhile; run /effort again", count)
            assert len(app.screen_stack) == 1

        await loading("/effort")
        gate.release.set()
        await shown(pilot, "EffortPicker")
        with app.host.hold_claim_for_test("turn"):  # a message that waited started one behind the open list
            await pilot.press("down", "enter")
            await ended("press Esc to interrupt, then /effort")
        provider.hang.add("/v1/chat/completions")
        await loading("/effort low")
        await send(pilot, "go")
        await until(pilot, provider.arrived.is_set)
        gate.release.set()
        await until(pilot, lambda: notices(app).count("press Esc to interrupt, then /effort") == 2)
        await send(pilot, "/effort high")
        await until(pilot, lambda: notices(app).count("press Esc to interrupt, then /effort") == 3)
        await pilot.press("escape")
        await until(pilot, lambda: not app.port.turn_active)
        assert app.provider.effort() == (None, None)  # type: ignore[union-attr]


async def test_an_ollama_model_has_no_effort_to_set(start: Callable[..., Any], provider: Provider) -> None:
    # Bug caught (AC22, R20): a list opens for a model whose requests never carry the level.
    async with start("qwen3") as (app, pilot):
        for command in ("/effort", "/effort low", "/effort default"):
            assert "qwen3 runs on Ollama; /effort is for hosted models" in await _say(pilot, app, command)
        assert len(app.screen_stack) == 1 and "/v1/models" not in provider.paths()
    async with start("openai/gpt-5") as (app, pilot):  # Ollama gets it, whatever its name says
        said = " ".join((await _say(pilot, app, "/effort")).split())
        assert "openai/gpt-5 runs on Ollama, because openai isn't connected; run /connect to use it there" in said


async def test_a_shared_session_refuses_it(serve: Any) -> None:
    # Bug caught (AC22, R20): the command goes to the daemon as a custom one, or ends the app for want of a host.
    served = await serve([])
    app = AgentApp(RemotePort(served.socket, served.workspace, client_id="A"))
    async with app.run_test(size=(100, 40)) as pilot:
        await until(pilot, lambda: bool(app.port.session_id) and not app.port.switching)
        for count, command in enumerate(("/effort", "/effort low"), 1):
            await send(pilot, command)
            await until(pilot, lambda count=count: notices(app).count("not available in --shared mode") == count)


def test_it_is_offered_and_explained() -> None:
    # Bug caught (AC23, R22): the command works, but `/`, `/help` or the README doesn't name it.
    readme = Path(__file__).parents[4] / "README.md"
    assert "effort" in BUILTINS and "/effort [level]" in HELP and "| `/effort [level]` |" in readme.read_text()
