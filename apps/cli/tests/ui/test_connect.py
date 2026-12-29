"""`/connect` and `/disconnect` in the app `agent` starts: a loopback server stands for the provider, and Ollama is down
unless a test says otherwise."""

from __future__ import annotations

import asyncio
import dataclasses
import json
import os
import threading
from collections.abc import AsyncIterator, Awaitable, Callable, Iterator
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import pytest
from engine.commands.builtins import BUILTINS
from engine.commands.loader import Command, Commands
from engine.config.settings import get_settings
from engine.mcp.trust import trust_store_path
from engine.permissions.config import global_settings_path
from engine.provider.connect import Draft
from engine.provider.presets import PRESETS
from engine.runtime import Runtime
from engine.testing.daemon import data_home, serve
from engine.testing.fakes import FakeCatalog, Gate
from engine.testing.plugin import LOCAL_TEST_PORTS
from sdk.models import ModelInfo
from sdk.provider import Done, TextDelta
from textual import events
from textual.pilot import Pilot
from textual.widget import Widget
from textual.widgets import Input, OptionList

import src.ui
from src.ui.app import AgentApp
from src.ui.remote import RemotePort
from src.ui.widgets.chat_input import ChatInput
from src.ui.widgets.key_hints import KeyHints
from src.ui.widgets.status import StatusBar
from src.ui.widgets.transcript import NoticeEntry
from tests.ui.conftest import AppFactory, reached, screen_text, scripted, settled, until

__all__ = ["data_home", "serve"]

KEY = "fake-key-0123456789"
NEW_KEY = "fake-key-9876543210"
SHORT = "zq7xk"  # a mistyped key
MODELS = [{"id": "a/claude", "context_length": 200_000}, {"id": "b/plain"}, {"id": "c/no-tools", "supported_parameters": ["seed"]}]


class Provider:
    """The provider's side: what it answers by path, and every request it got."""

    def __init__(self) -> None:
        self.replies: dict[str, tuple[int, Any]] = {"/v1/key": (200, {"data": {}}), "/v1/models": (200, {"data": MODELS})}
        self.chat = ["hello from the provider"]
        self.hang: set[str] = set()  # paths that never answer
        self.requests: list[tuple[str, str | None, Any]] = []  # path, authorization, body
        self.arrived = threading.Event()  # a request that hangs came in
        self.release = threading.Event()
        provider = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, format: str, *args: Any) -> None:
                pass

            def _answer(self) -> None:
                length = int(self.headers.get("content-length") or 0)
                body = json.loads(self.rfile.read(length)) if length else None
                provider.requests.append((self.path, self.headers.get("authorization"), body))
                if any(self.path.startswith(path) for path in provider.hang):
                    provider.arrived.set()
                    provider.release.wait(20)
                    return
                status, found = provider.replies.get(self.path, (404, {}))
                if self.path == "/v1/chat/completions" and self.path not in provider.replies:
                    status = 200
                    chunk = {"choices": [{"delta": {"content": provider.chat.pop(0)}}]}
                    raw = b"data: %s\n\ndata: [DONE]\n\n" % json.dumps(chunk).encode()
                else:
                    raw = json.dumps(found).encode()
                self.send_response(status)
                self.send_header("content-length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)

            do_GET = do_POST = _answer

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.server.daemon_threads = True
        self.port = self.server.server_address[1]
        self.url = f"http://127.0.0.1:{self.port}/v1"

    def paths(self) -> list[str]:
        return [path for path, _, _ in self.requests]

    def keys(self, path: str) -> list[str | None]:
        return [key for asked, key, _ in self.requests if asked == path]


@pytest.fixture
def provider(monkeypatch: pytest.MonkeyPatch) -> Iterator[Provider]:
    """The server, with every listed provider's address pointing at it."""
    fake = Provider()
    LOCAL_TEST_PORTS.add(fake.port)
    thread = threading.Thread(target=fake.server.serve_forever, args=(0.02,), daemon=True)
    thread.start()
    for name in PRESETS:
        monkeypatch.setitem(PRESETS, name, dataclasses.replace(PRESETS[name], base_url=fake.url))
    yield fake
    fake.release.set()
    fake.server.shutdown()
    fake.server.server_close()
    thread.join(5)
    LOCAL_TEST_PORTS.discard(fake.port)


Launch = Callable[..., Awaitable[AgentApp]]


@pytest.fixture
def launch(tmp_path: Path, provider: Provider, monkeypatch: pytest.MonkeyPatch) -> Launch:
    """The app as `agent` builds it, in an empty folder, with these global settings."""
    folder = tmp_path / "ws"
    folder.mkdir()
    monkeypatch.chdir(folder)  # `.env` is read from here: never the developer's
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    for name in ("OPENROUTER_API_KEY", "OPENAI_API_KEY", "AGENT_NUM_CTX", "AGENT_MODEL"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(Runtime, "kill_all", lambda self: None)  # the test runs the app after `run` returned

    async def start(settings: dict[str, Any] | None = None, *, ollama: str = "down") -> AgentApp:
        monkeypatch.setenv("AGENT_OLLAMA_URL", "http://127.0.0.1:1" if ollama == "down" else f"http://127.0.0.1:{provider.port}")
        if ollama == "down":
            LOCAL_TEST_PORTS.add(1)  # refused by the system, not by the test's network guard
        else:
            provider.replies["/api/tags"] = (200, {"models": []})
        path = global_settings_path()
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(settings or {}))
        get_settings.cache_clear()
        built: list[AgentApp] = []
        monkeypatch.setattr(AgentApp, "run", lambda self: built.append(self))
        await asyncio.to_thread(src.ui.run, folder)
        if ollama == "hangs":  # from the app's own first question on: the launch gives up on it after its own limit
            provider.hang.add("/api/")
        app = built[0]
        app._platform = "darwin"  # copies go to the fake
        return app

    return start


@pytest.fixture(autouse=True)
async def _port_one() -> AsyncIterator[None]:
    yield
    LOCAL_TEST_PORTS.discard(1)


def store() -> Path:
    return trust_store_path(name="providers.json")


def notices(app: AgentApp) -> str:
    return "\n".join(entry.text for entry in app.query(NoticeEntry))


def rows(app: AgentApp) -> list[str]:
    options = app.screen.query_one(OptionList)
    return [str(options.get_option_at_index(n).prompt) for n in range(options.option_count)]


def saved() -> dict[str, Any]:
    return json.loads(store().read_text())["providers"] if store().exists() else {}


async def shown(pilot: Pilot, name: str) -> None:
    """The dialog `name` is on top and has a widget with focus, so a key pressed now is its."""
    app = pilot.app
    await until(pilot, lambda: type(app.screen).__name__ == name and app.screen.is_mounted and app.focused is not None)


async def said(pilot: Pilot, app: AgentApp, text: str) -> None:
    await until(pilot, lambda: text in " ".join(screen_text(app).split()) or text in notices(app))


async def idle(pilot: Pilot, app: AgentApp) -> None:
    """No dialog and nothing being connected."""
    await until(pilot, lambda: len(app.screen_stack) == 1 and not app.port.switching)
    await pilot.pause()


async def send(pilot: Pilot, text: str) -> None:
    """`text` in the box and one Enter: a key at a time takes seconds, and typing isn't what is tested."""
    pilot.app.query_one(ChatInput).insert(text)
    await pilot.press("enter")


async def begin(pilot: Pilot, app: AgentApp, command: str, dialog: str) -> None:
    await idle(pilot, app)  # the launch holds the switch until its hooks are done
    await send(pilot, command)
    await shown(pilot, dialog)


async def paste(pilot: Pilot, text: str) -> None:
    """What the terminal sends for a paste."""
    pilot.app.post_message(events.Paste(text))
    await pilot.pause()


async def connect(pilot: Pilot, app: AgentApp, name: str = "openrouter", key: str = KEY, *, pick: bool = True) -> None:
    """Connect a listed provider with `key`, and pick its first model or leave the list."""
    await begin(pilot, app, f"/connect {name}", "KeyScreen")
    await paste(pilot, key)
    await pilot.press("enter")
    await shown(pilot, "ModelPicker")
    await pilot.press("enter" if pick else "escape")
    await idle(pilot, app)


# connecting


@pytest.mark.parametrize("ollama", ["down", "hangs"])
async def test_from_no_model_to_a_reply_while_ollama_is_down(launch: Launch, provider: Provider, ollama: str) -> None:
    # Bug caught (AC11, AC21, AC22, R27): a step waits for Ollama or fails because of it; the message at the start does not
    # name `/connect`; the picked model isn't used, or Ollama's late answer says "not ready" about the hosted one.
    app = await launch(ollama=ollama)
    async with app.run_test(size=(100, 40)) as pilot:
        if ollama == "down":
            await said(pilot, app, "start it with `ollama serve`, or run /connect to use a hosted model")
        await begin(pilot, app, "/connect", "ConnectPicker")
        await pilot.press("enter")
        await shown(pilot, "KeyScreen")
        assert "https://openrouter.ai/keys" in screen_text(app)
        await paste(pilot, NEW_KEY)
        await paste(pilot, f"\n  {KEY}  \nmore")  # instead of the first
        await pilot.press("enter")
        await shown(pilot, "ModelPicker")
        assert [row.split()[0] for row in rows(app)] == ["openrouter/a/claude", "openrouter/b/plain"]
        await pilot.press(*"CLAUDE", "enter")
        await idle(pilot, app)
        status = app.query_one(StatusBar)
        assert (app.port.model, status.model, status.window) == ("openrouter/a/claude", "openrouter/a/claude", 200_000)
        assert "Connected openrouter." in notices(app)
        await send(pilot, "hi there")
        await said(pilot, app, "hello from the provider")
        await until(pilot, lambda: not app.query_one(StatusBar).error)
        assert provider.requests[-1][1] == f"Bearer {KEY}"
        assert provider.keys("/v1/key") == [f"Bearer {KEY}"] and saved()["openrouter"]["key"] == KEY
        said_before = notices(app)
        provider.release.set()  # Ollama's answer to the check at the start comes now
        await pilot.pause(0.3)
        assert not status.error and notices(app) == said_before

        await connect(pilot, app, "openai", NEW_KEY)
        provider.chat = ["and from the other"]
        await send(pilot, "go on")
        await said(pilot, app, "and from the other")
        body = provider.requests[-1][2]
        texts = [message["content"] for message in body["messages"]]
        assert provider.requests[-1][1] == f"Bearer {NEW_KEY}" and "hello from the provider" in texts
        assert [text for text in texts if "hi there" in text] and "go on" in texts[-1]


@pytest.mark.parametrize("source", ["settings", "AGENT_MODEL"])
async def test_a_model_named_before_its_provider_was_connected_is_really_used(
    launch: Launch, provider: Provider, source: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Bug caught (R13): the name is the same, so a picker marks it as current and a pick says "Already using", while every
    # message still goes to Ollama.
    if source == "settings":
        (tmp_path / "ws" / ".agent").mkdir()
        (tmp_path / "ws" / ".agent" / "settings.json").write_text(json.dumps({"model": "openrouter/a/claude"}))
    else:
        monkeypatch.setenv("AGENT_MODEL", "openrouter/a/claude")
    app = await launch()
    async with app.run_test(size=(100, 60)) as pilot:
        await idle(pilot, app)
        assert app.port.model == "openrouter/a/claude"
        await begin(pilot, app, "/connect openrouter", "KeyScreen")
        await paste(pilot, KEY)
        await pilot.press("enter")
        await shown(pilot, "ModelPicker")
        if source == "AGENT_MODEL":  # picked with `/model` instead
            await pilot.press("escape")
            await idle(pilot, app)
            await send(pilot, "too early")
            await said(pilot, app, "or run /model to pick a hosted one")
            await until(pilot, lambda: not app.port.turn_active)
            app.query_one(ChatInput).load_text("")
            await send(pilot, "/effort")  # says the way out too, not only that it is Ollama's
            await said(pilot, app, "still runs on Ollama; run /model openrouter/a/claude to use it on openrouter")
            await send(pilot, "/model")
            await shown(pilot, "ModelPicker")
        assert "openrouter/a/claude" in rows(app)[0] and not [row for row in rows(app) if row.startswith("*")]
        await pilot.press("enter")
        await idle(pilot, app)
        await until(pilot, lambda: app.query_one(StatusBar).window == 200_000)
        await send(pilot, "hi there")
        await said(pilot, app, "hello from the provider")
        await until(pilot, lambda: not app.port.turn_active)
        await send(pilot, "/model")
        await shown(pilot, "ModelPicker")
        assert rows(app)[0].startswith("* openrouter/a/claude")


async def test_the_key_is_never_shown_and_can_not_be_copied_cut_or_brought_back(
    launch: Launch, provider: Provider, clipboard: list[str]
) -> None:
    # Bug caught (AC4, R5): the field draws the key (or how long it is), a refused one is repeated, or an editing key, the
    # mouse or ctrl+c on a selection takes it out of the dialog.
    app = await launch()
    async with app.run_test(size=(80, 24)) as pilot:
        await begin(pilot, app, "/connect openrouter", "KeyScreen")
        for bad, reason in ((SHORT, "at least 8 characters"), (f"{SHORT} {SHORT}", "must not contain spaces"), ("", "No key was given")):
            await paste(pilot, bad)
            await pilot.press("enter")
            await said(pilot, app, reason)
            assert SHORT not in screen_text(app)
        assert provider.requests == []
        await pilot.press(*SHORT)
        short = screen_text(app)
        await paste(pilot, KEY)
        assert screen_text(app) == short and "•" in short  # something was typed, not what or how much
        field = app.focused
        assert isinstance(field, Widget)
        for keys in (("ctrl+a",), ("home", "shift+end"), ("ctrl+shift+a",), ("shift+home",)):
            await pilot.press(*keys, "ctrl+x", "super+c", "ctrl+f", "ctrl+g", "ctrl+y", "ctrl+n")
            assert not app._take_selection()
        await pilot.mouse_down(field, offset=(3, 1))
        await pilot.hover(field, offset=(20, 1))
        await pilot.mouse_up(field, offset=(20, 1))
        assert not app.screen.get_selected_text() and not app._take_selection()
        await pilot.press("ctrl+u")
        empty = screen_text(app)
        assert "•" not in empty
        await pilot.press("ctrl+z", "ctrl+y", "ctrl+v", "up")
        assert screen_text(app) == empty
        assert KEY not in empty and app.clipboard == "" and clipboard == []
        provider.replies["/v1/key"] = (401, {"error": {"message": f"bad key {KEY}"}})
        await paste(pilot, KEY)
        await pilot.press("enter")
        await said(pilot, app, "openrouter refused this key")
        await pilot.press("ctrl+z")
        assert KEY not in screen_text(app) and "•" not in screen_text(app)
        await pilot.press("escape")
        await idle(pilot, app)
        await pilot.press("up")
        assert app.query_one(ChatInput).text == "/connect openrouter"
        assert KEY not in notices(app) and saved() == {}


async def test_a_key_is_checked_once_and_a_failed_check_keeps_the_dialog(launch: Launch, provider: Provider) -> None:
    # Bug caught (AC5, AC10, R7, R12): two quick Enters check twice or skip the check; a refused or unanswered one is saved,
    # closes the dialog or replaces the working key; Enter doesn't try the same key again.
    app = await launch()
    async with app.run_test(size=(80, 24)) as pilot:
        await connect(pilot, app)
        provider.requests.clear()
        await begin(pilot, app, "/connect openrouter", "KeyScreen")
        await paste(pilot, NEW_KEY)
        provider.hang.add("/v1/key")
        await pilot.press("enter", "enter")
        await said(pilot, app, "Checking")
        await until(pilot, provider.arrived.is_set)
        await paste(pilot, "typed-while-checking")
        await pilot.press("enter")
        assert provider.paths() == ["/v1/key"] and "•" not in screen_text(app)
        await pilot.press("escape")
        await idle(pilot, app)
        assert saved()["openrouter"]["key"] == KEY

        provider.hang.clear()
        await begin(pilot, app, "/connect openrouter", "KeyScreen")
        for status, text in ((403, "openrouter refused this key"), (500, "openrouter: HTTP 500")):
            provider.replies["/v1/key"] = (status, {})
            await paste(pilot, NEW_KEY)
            await pilot.press("enter")
            await said(pilot, app, text)
            await said(pilot, app, "Nothing was saved")
            assert "•" not in screen_text(app) and saved()["openrouter"]["key"] == KEY
        await type_a_reply(pilot, app, provider, KEY)
        provider.replies["/v1/key"] = (200, {})
        await pilot.press("enter")  # the same key again
        await shown(pilot, "ModelPicker")
        await pilot.press("escape")
        await idle(pilot, app)
        assert saved()["openrouter"]["key"] == NEW_KEY and app.port.model == "openrouter/a/claude"
        assert provider.keys("/v1/key")[-2:] == [f"Bearer {NEW_KEY}"] * 2


async def type_a_reply(pilot: Pilot, app: AgentApp, provider: Provider, key: str) -> None:
    """The model in use still answers, with `key` (behind the dialog: asked of the provider itself)."""
    from sdk.provider import Message

    provider.chat = ["still here"]
    found = [event async for event in app.provider.stream([Message("user", "x")], [])]
    assert "still here" in repr(found) and provider.keys("/v1/chat/completions")[-1] == f"Bearer {key}"


async def test_lm_studio_is_asked_without_a_key_first(launch: Launch, provider: Provider) -> None:
    # Bug caught (AC5, R6): a key is asked for before the server wants one, or a server that wants one can't be connected.
    app = await launch()
    async with app.run_test(size=(80, 24)) as pilot:
        await idle(pilot, app)
        provider.replies["/v1/models"] = (500, {})
        await send(pilot, "/connect lmstudio")
        await said(pilot, app, "lmstudio: HTTP 500")
        provider.replies["/v1/models"] = (200, {"data": MODELS})
        await pilot.press("enter")  # nothing has the focus: Enter tries again all the same
        await shown(pilot, "ModelPicker")
        await pilot.press("enter")
        await idle(pilot, app)
        assert saved() == {"lmstudio": {"baseURL": provider.url}} and set(provider.keys("/v1/models")) == {None}

        provider.replies["/v1/models"] = (401, {})
        await send(pilot, "/connect lmstudio")
        await shown(pilot, "KeyScreen")
        await said(pilot, app, "lmstudio asks for a key")
        provider.replies["/v1/models"] = (200, {"data": MODELS})
        await paste(pilot, KEY)
        await pilot.press("enter")
        await shown(pilot, "ModelPicker")
        assert saved()["lmstudio"]["key"] == KEY


@pytest.mark.parametrize("step", ["list", "custom", "choice", "key", "check"])
async def test_escape_at_any_step_changes_nothing(launch: Launch, provider: Provider, step: str, monkeypatch: pytest.MonkeyPatch) -> None:
    # Bug caught (AC3, R4): Esc saves a half-made provider, leaves the app refusing messages, or lets a check go on.
    if step == "choice":
        monkeypatch.setenv("OPENROUTER_API_KEY", KEY)
    provider.hang.add("/v1/key")
    app = await launch()
    async with app.run_test(size=(80, 24)) as pilot:
        model = app.port.model
        command, dialog = {"list": ("/connect", "ConnectPicker"), "custom": ("/connect custom", "CustomScreen")}.get(
            step, ("/connect openrouter", "KeyScreen")
        )
        await begin(pilot, app, command, dialog)
        if step in ("key", "check"):
            await paste(pilot, KEY)
        if step == "check":
            await pilot.press("enter")
            await until(pilot, provider.arrived.is_set)
        await pilot.press("escape")
        await idle(pilot, app)
        assert not [worker for worker in app.workers if worker.group == "connect-check"]
        assert not store().exists() and app.port.model == model and app.port.message_refusal() is None
        assert "Connected" not in notices(app) and len(provider.requests) == int(step == "check")


async def test_the_variable_can_be_used_instead_and_only_its_name_is_saved(
    launch: Launch, provider: Provider, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Bug caught (AC6, R8): the variable isn't offered, an Enter too many chooses it, or its value is saved.
    monkeypatch.setenv("OPENROUTER_API_KEY", KEY)
    app = await launch()
    async with app.run_test(size=(80, 24)) as pilot:
        await begin(pilot, app, "/connect openrouter", "KeyScreen")
        assert rows(app) == ["Use OPENROUTER_API_KEY", "Paste a key"]
        await pilot.press("enter")
        assert provider.requests == [] and "arrows" in screen_text(app) and "Enter to go on" not in screen_text(app)
        provider.replies["/v1/key"] = (401, {})
        await pilot.press("down", "enter")
        await said(pilot, app, "openrouter refused the key in OPENROUTER_API_KEY")
        assert KEY not in screen_text(app) and "arrows" not in screen_text(app) and "Enter to go on" in screen_text(app)
        await pilot.press("escape")
        await idle(pilot, app)
        provider.replies["/v1/key"] = (200, {})
        await begin(pilot, app, "/connect openrouter", "KeyScreen")
        await pilot.press("down", "enter")
        await shown(pilot, "ModelPicker")
        assert saved() == {"openrouter": {"baseURL": provider.url, "keyEnv": "OPENROUTER_API_KEY"}}
        await pilot.press("escape")
        await idle(pilot, app)
        await send(pilot, "/providers")  # the live list, not the launch's (AC14)
        await said(pilot, app, "connected key: OPENROUTER_API_KEY (set)")


async def test_a_custom_address_is_checked_before_anything_is_asked(launch: Launch, provider: Provider) -> None:
    # Bug caught (AC2, R3, R6): a taken name or a plain http address goes on, a server without a key can't be
    # connected, or a second Enter after a mistyped key connects without one.
    app = await launch({"providers": {"own": {"baseURL": "https://o.example/v1"}}})
    async with app.run_test(size=(80, 24)) as pilot:
        await begin(pilot, app, "/connect custom", "CustomScreen")
        name, url = app.screen.query(Input)
        for bad, reason in (("Ollama", "must match"), ("openrouter", "one of the listed providers"), ("own", "settings.json")):
            name.value = bad
            await pilot.press("enter")
            await said(pilot, app, reason)
            assert app.focused is name
        name.value = "mine"
        await pilot.press("enter")
        await until(pilot, lambda: app.focused is url)
        url.value = "http://example.com"
        await pilot.press("enter")
        await said(pilot, app, "https")
        assert type(app.screen).__name__ == "CustomScreen" and provider.requests == []
        url.value = f"{provider.url}/"
        await pilot.press("enter")
        await shown(pilot, "KeyScreen")
        for key, status, reason, asked in ((SHORT, 200, "at least 8 characters", 0), (KEY, 401, "mine refused this key", 1)):
            provider.replies["/v1/models"] = (status, {"data": MODELS})
            await paste(pilot, key)
            await pilot.press("enter")
            await said(pilot, app, reason)
            await said(pilot, app, "press Esc and run /connect again")
            await pilot.press("enter")  # must not go on without the key that was meant
            await said(pilot, app, "No key was given")
            assert type(app.screen).__name__ == "KeyScreen" and len(provider.requests) == asked
            await pilot.press("escape")
            await begin(pilot, app, "/connect custom", "CustomScreen")
            name, url = app.screen.query(Input)
            name.value, url.value = "mine", provider.url
            url.focus()
            await pilot.press("enter")
            await shown(pilot, "KeyScreen")
        provider.replies["/v1/models"] = (200, {"data": MODELS})
        provider.requests.clear()
        await pilot.press("enter")  # no key
        await shown(pilot, "ModelPicker")
        assert saved() == {"mine": {"baseURL": provider.url}} and provider.keys("/v1/models")[0] is None
        await pilot.press("escape")
        await idle(pilot, app)
        assert "mine stays connected" in notices(app)
        await begin(pilot, app, "/connect", "ConnectPicker")
        assert "connected: mine" in rows(app)[-1] and "connected" not in rows(app)[0]


@pytest.mark.parametrize("case", ["empty", "fails", "escape"])
async def test_a_provider_without_a_model_list_stays_connected(
    launch: Launch, provider: Provider, case: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Bug caught (edge cases): the key passed, and an empty, broken or slow list undoes it, hangs the app or opens an
    # empty picker; or Esc can't stop the wait; or a file that others can read since is not mentioned.
    provider.replies["/v1/models"] = (200, {"data": []}) if case == "empty" else (500, {})
    if case == "escape":
        provider.hang.add("/v1/models")
    app = await launch()
    assert app.connections is not None
    save = app.connections.save

    async def save_and_expose(draft: Draft) -> None:
        await save(draft)
        store().chmod(0o644)  # by someone else, right after

    if case == "empty":
        monkeypatch.setattr(app.connections, "save", save_and_expose)
    async with app.run_test(size=(80, 24)) as pilot:
        await begin(pilot, app, "/connect openrouter", "KeyScreen")
        await paste(pilot, KEY)
        await pilot.press("enter")
        if case == "empty":
            await said(pilot, app, "chmod 600")
        if case == "escape":
            await until(pilot, lambda: provider.arrived.is_set() and len(app.screen_stack) == 1)
            await pilot.press("escape")
        await said(pilot, app, "/model later")
        await idle(pilot, app)
        assert "openrouter" in saved() and app.port.model == "qwen2.5:7b-instruct"


async def test_while_the_model_list_loads_the_app_says_so_and_no_picker_covers_another_dialog(
    launch: Launch, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Bug caught: a message sent meanwhile is told that a session is loading, with no way out; the list opens over a
    # dialog that came up meanwhile and takes its keys.
    app = await launch()
    assert app.connections is not None
    models, loaded = app.connections.models, asyncio.Event()

    async def slow(name: str) -> list[ModelInfo]:
        await loaded.wait()
        return await models(name)

    monkeypatch.setattr(app.connections, "models", slow)
    async with app.run_test(size=(100, 40)) as pilot:
        await begin(pilot, app, "/connect openrouter", "KeyScreen")
        await paste(pilot, KEY)
        await pilot.press("enter")
        await until(pilot, lambda: "Esc" in app.query_one(KeyHints).plain and "openrouter" in app.query_one(KeyHints).plain)
        await send(pilot, "hello")
        await said(pilot, app, "busy — the model list of openrouter is loading; Esc stops it")
        assert "a session is loading" not in notices(app) and app.query_one(ChatInput).text == "hello"
        app.query_one(ChatInput).load_text("")
        await send(pilot, "/theme")
        await shown(pilot, "ThemePicker")
        loaded.set()
        await said(pilot, app, "openrouter stays connected")
        await until(pilot, lambda: not app.port.switching)
        assert [type(screen).__name__ for screen in app.screen_stack[1:]] == ["ThemePicker"]
        assert "loading" not in app.query_one(KeyHints).plain and "after closing" in notices(app)
        await pilot.press("escape")
        await idle(pilot, app)
        assert app.host.begin_switch() and "a session is loading" in (app.port.message_refusal() or "")


@pytest.mark.parametrize("step", ["check", "save"])
async def test_an_error_nobody_expected_neither_ends_the_app_nor_shows_the_key(launch: Launch, step: str) -> None:
    # Bug caught (R5): it leaves the worker, and Textual's crash screen prints the variables; or its text is shown.
    app = await launch()

    async def broken(draft: object) -> None:
        raise RuntimeError(f"cannot send {KEY}")

    assert app.connections is not None
    setattr(app.connections, step, broken)
    async with app.run_test(size=(80, 24)) as pilot:
        await begin(pilot, app, "/connect openrouter", "KeyScreen")
        await paste(pilot, KEY)
        await pilot.press("enter")
        await said(pilot, app, "(RuntimeError)")
        assert KEY not in screen_text(app) and KEY not in notices(app)
        await pilot.press("escape")
        await idle(pilot, app)
        assert app.port.message_refusal() is None and not store().exists()


# what is typed after `/connect`


@pytest.mark.parametrize(
    ("text", "sent"),
    [
        (f"/connect {KEY}", "enter"),
        (f"/connect {KEY}", "ctrl+n"),
        (f" /queue  /connect\t{KEY}", "enter"),
        (f"/CONNECT openrouter {KEY}", "ctrl+n"),
        (f"/connect{KEY}", "enter"),
        (f"/queue /connect:{KEY}", "enter"),
        (f"/Connect={KEY}", "ctrl+n"),
        (f"/connectopenrouter {KEY}", "enter"),
        (f"/disconnect {KEY}", "enter"),
        (f"/queue /disconnect:{KEY} x", "enter"),
    ],
)
async def test_a_key_typed_after_the_command_is_not_kept(make_app: AppFactory, text: str, sent: str, tmp_path: Path) -> None:
    # Bug caught (AC1, R2): the text is repeated, recalled with Up, saved to the history file, queued during a turn, put back
    # in the box after Esc, brought back by undo, or saved in the session.
    from src.ui.history import PromptHistory

    gate = Gate()
    history = PromptHistory(tmp_path / "h" / "prompts.history", str)
    app = make_app([[gate, TextDelta("ok"), Done(1, 1)]], history=history)
    async with app.run_test(size=(80, 24)) as pilot:
        await settled(app)
        await send(pilot, "go")
        await reached(gate)
        box = app.query_one(ChatInput)
        box.insert(text)
        await pilot.press(sent)
        command = "/disconnect" if "/disconnect" in text else "/connect"
        await said(pilot, app, "that provider is not connected" if command == "/disconnect" else "openrouter, openai, lmstudio or custom")
        await pilot.press("ctrl+z")
        assert box.text == ""
        await pilot.press("escape")
        await settled(app)
        await pilot.press("ctrl+z")
        assert KEY not in box.text and KEY not in screen_text(app) and KEY not in notices(app)
        box.load_text("")
        await pilot.press("up")
        assert box.text.lower().split()[-1] == command
    files = [f for f in (*tmp_path.rglob("*"), *Path(os.environ["AGENT_SESSIONS_DIR"]).rglob("*")) if f.is_file()]
    assert history.path in files and not [f for f in files if KEY in f.read_text()]


async def test_a_custom_command_whose_name_starts_with_connect_still_runs(make_app: AppFactory) -> None:
    # Bug caught (R2): the user's own `/connect-db` is refused, or loses its arguments in the prompt or the history.
    commands = Commands({"connect-db": Command("connect-db", "Open $ARGUMENTS", None, "project")}, ())
    app = make_app([[TextDelta("ok"), Done(1, 1)]], commands=commands)
    async with app.run_test(size=(80, 24)) as pilot:
        await settled(app)
        await send(pilot, "/connect-db main now")
        await until(pilot, lambda: bool(scripted(app).requests))
        await settled(app)
        assert "Open main now" in repr(scripted(app).requests[0])
        await pilot.press("up")
        assert app.query_one(ChatInput).text == "/connect-db main now"


# when it is refused


async def test_both_commands_are_refused_during_a_turn_and_without_their_data(launch: Launch, provider: Provider, monkeypatch: pytest.MonkeyPatch) -> None:
    # Bug caught (AC17, R20, R11): a provider changes under a running turn; or a key is asked for that can't be saved.
    app = await launch()
    async with app.run_test(size=(100, 40)) as pilot:
        await connect(pilot, app)
        provider.hang.add("/v1/chat/completions")
        await send(pilot, "go")
        await until(pilot, provider.arrived.is_set)
        for command in ("/connect openai", "/disconnect"):
            await send(pilot, command)
            await said(pilot, app, f"press Esc to interrupt, then {command.split()[0]}")
        await pilot.press("escape")
        await until(pilot, lambda: not app.port.turn_active)
        app.query_one(ChatInput).load_text("")
        store().chmod(0o644)
        for command in ("/connect openai", "/disconnect openrouter", "/disconnect openai"):
            await send(pilot, command)
            await said(pilot, app, f"{command.split()[0]}: ")
            await idle(pilot, app)
        assert notices(app).count("chmod 600") == 3 and len(app.screen_stack) == 1

        for command, dialog, keys, text in (
            ("/connect openai", "KeyScreen", ("enter",), "openai is not connected: "),
            ("/disconnect openrouter", "DisconnectScreen", ("tab", "enter"), "openrouter is still connected: "),
        ):
            store().chmod(0o600)
            await begin(pilot, app, command, dialog)
            await paste(pilot, NEW_KEY)
            store().chmod(0o644)  # while the dialog is open
            await pilot.press(*keys)
            await said(pilot, app, text)
            await idle(pilot, app)
        assert notices(app).count("chmod 600") == 5 and "failed (" not in notices(app)
        assert list(saved()) == ["openrouter"] and app.port.model == "openrouter/a/claude"


async def test_neither_command_works_in_a_shared_session(serve) -> None:
    # Bug caught (AC17, R20): the text after the command goes to the daemon, or a client changes the daemon's providers.
    served = await serve([[TextDelta("ok"), Done(1, 1)]])
    app = AgentApp(RemotePort(served.socket, served.workspace, client_id="A"))
    async with app.run_test(size=(100, 40)) as pilot:
        await until(pilot, lambda: bool(app.port.session_id) and not app.port.switching)
        for command in ("/connect", f"/connect {KEY}", "/disconnect"):
            before = notices(app).count("--shared mode")
            await send(pilot, command)
            await until(pilot, lambda before=before: notices(app).count("--shared mode") > before)
        assert KEY not in notices(app) and served.provider.requests == []


# removing


async def test_disconnecting_the_provider_in_use_goes_back_to_the_local_model(launch: Launch, provider: Provider) -> None:
    # Bug caught (AC16, R19): the key stays on disk, a later message still goes to the provider, the app waits for Ollama, or
    # a removal happens without a yes, or the effort chosen before outlives it (cost-effort AC20).
    app = await launch(ollama="hangs")
    async with app.run_test(size=(100, 40)) as pilot:
        await idle(pilot, app)
        await send(pilot, "/disconnect")
        await said(pilot, app, "Nothing is connected")
        await idle(pilot, app)
        await send(pilot, "/model")  # its list waits for Ollama
        await until(pilot, app._picking)
        await send(pilot, "/connect openrouter")
        await said(pilot, app, "Another dialog is open; run /connect again after closing it")
        await pilot.press("escape")
        await until(pilot, lambda: not app._picking())
        await connect(pilot, app)
        await connect(pilot, app, "openai", NEW_KEY)
        assert app.port.model == "openai/a/claude"
        await send(pilot, "/effort low")
        await said(pilot, app, "Effort low for openai/a/claude")
        await begin(pilot, app, "/disconnect", "DisconnectPicker")
        assert [row.split()[0] for row in rows(app)] == ["openai", "openrouter"]
        await pilot.press("enter")
        await shown(pilot, "DisconnectScreen")
        await pilot.press("enter")  # Cancel comes first
        await idle(pilot, app)
        assert set(saved()) == {"openai", "openrouter"}

        asked = len([path for path in provider.paths() if path.startswith("/v1/")])
        await begin(pilot, app, "/disconnect openai", "DisconnectScreen")
        await pilot.press("tab", "enter")
        await idle(pilot, app)
        assert set(saved()) == {"openrouter"} and NEW_KEY not in store().read_text()
        assert "Disconnected openai; its key was removed." in notices(app)
        assert "Model: qwen2.5:7b-instruct (context 8,192)" in notices(app)
        assert app.port.model == app.query_one(StatusBar).model == "qwen2.5:7b-instruct"
        await send(pilot, "still there?")
        await until(pilot, lambda: provider.paths()[-1].startswith("/api/"))
        await pilot.press("escape")
        await until(pilot, lambda: not app.port.turn_active)
        assert len([path for path in provider.paths() if path.startswith("/v1/")]) == asked
        app.query_one(ChatInput).load_text("")
        await send(pilot, "/providers")
        await until(pilot, lambda: "connected key: saved" in notices(app))
        assert KEY not in notices(app) and "openai " not in notices(app).rsplit("openrouter http", 1)[1]
        await connect(pilot, app, "openai", NEW_KEY)
        await send(pilot, "back again")
        await said(pilot, app, "hello from the provider")
        assert provider.requests[-1][0] == "/v1/chat/completions" and "reasoning_effort" not in provider.requests[-1][2]


async def test_a_switch_that_is_refused_after_the_removal_is_said(launch: Launch, provider: Provider) -> None:
    # Bug caught (R19): the app crashes on, or is silent about, a provider that is gone while its model is still in use.
    app = await launch()
    async with app.run_test(size=(100, 40)) as pilot:
        await connect(pilot, app)
        app.host.elsewhere = lambda: True
        await begin(pilot, app, "/disconnect openrouter", "DisconnectScreen")
        await pilot.press("tab", "enter")
        await said(pilot, app, "pick another with /model")
        await idle(pilot, app)
        assert saved() == {} and app.port.model == "openrouter/a/claude"


async def test_a_key_that_the_settings_hide_is_offered_and_the_settings_provider_stays(launch: Launch, provider: Provider) -> None:
    # Bug caught (R19): the user's own provider is offered for removal, or a saved key it hides can't be removed.
    first = await launch()
    async with first.run_test(size=(100, 40)) as pilot:
        await connect(pilot, first)
    own = {"baseURL": provider.url}
    app = await launch({"providers": {"openrouter": own, "plain": own}, "model": "x"})
    async with app.run_test(size=(100, 40)) as pilot:
        await idle(pilot, app)
        assert app.port.model == "openrouter/a/claude"  # the settings' provider, in use
        for command, text in (("/disconnect plain", "plain is defined in the global settings.json"), (f"/disconnect {KEY}", "not connected"), ("/connect openrouter", "change it there")):
            await send(pilot, command)
            await said(pilot, app, text)
            await idle(pilot, app)
            await pilot.press("up")
            assert app.query_one(ChatInput).text == command.replace(f" {KEY}", "")
            app.query_one(ChatInput).load_text("")
        assert KEY not in notices(app)
        await begin(pilot, app, "/disconnect", "DisconnectPicker")
        assert rows(app) == ["openrouter (saved, not used: settings.json defines it)"]
        await pilot.press("enter")
        await shown(pilot, "DisconnectScreen")
        await pilot.press("tab", "enter")
        await idle(pilot, app)
        assert saved() == {} and app.port.model == "openrouter/a/claude"
        assert "openrouter in settings.json stays as it is" in notices(app)
        await send(pilot, "hi")
        await said(pilot, app, "hello from the provider")
        assert provider.requests[-1][1] is None


async def test_a_key_is_nowhere_but_in_its_file_and_after_disconnecting_nowhere(
    launch: Launch, provider: Provider, caplog: pytest.LogCaptureFixture, tmp_path: Path
) -> None:
    # Bug caught (NFR1, AC18): the key is drawn, logged, or saved in the prompt history or the session, also when the
    # server repeats it, when it is typed as a message, or when a new one replaced it.
    caplog.set_level("DEBUG")
    app = await launch()
    seen = ""
    async with app.run_test(size=(100, 60)) as pilot:
        await connect(pilot, app)
        provider.chat = [f"your key is {KEY}"]
        await send(pilot, "one")
        await said(pilot, app, "your key is")
        await until(pilot, lambda: not app.port.turn_active)
        provider.replies["/v1/chat/completions"] = (401, {"error": {"message": f"bad key {KEY}"}})
        await send(pilot, "two")
        await said(pilot, app, "run /connect again")
        await until(pilot, lambda: not app.port.turn_active)
        seen += screen_text(app) + notices(app)
        app.query_one(ChatInput).load_text("")
        await connect(pilot, app, key=NEW_KEY, pick=False)
        seen += screen_text(app)
        assert KEY not in store().read_text() and NEW_KEY in store().read_text()
        await begin(pilot, app, "/disconnect openrouter", "DisconnectScreen")
        seen += screen_text(app)
        unready = notices(app).count("Cannot reach Ollama")
        await pilot.press("tab", "enter")
        await idle(pilot, app)
        await until(pilot, lambda: notices(app).count("Cannot reach Ollama") > unready)  # the local model is asked about
        assert app.query_one(StatusBar).error == "not ready"
        await send(pilot, "/model")
        await said(pilot, app, "Could not list the installed models: Cannot reach Ollama")
        listed = notices(app).split("Could not list the installed models")[-1]
        assert "run /connect to use a hosted model" in listed and "openrouter" not in listed
        seen += screen_text(app) + notices(app)
        app.prompts.add(f"what is {NEW_KEY}")  # still known to the redactor
    folders = (tmp_path, Path(os.environ["AGENT_SESSIONS_DIR"]), Path(os.environ["XDG_DATA_HOME"]), Path(os.environ["XDG_CONFIG_HOME"]))
    files = {path: path.read_bytes().decode("utf-8", "replace") for folder in folders for path in folder.rglob("*") if path.is_file()}
    assert any(path.name == "prompts.history" for path in files) and any(path.suffix == ".jsonl" for path in files)
    places = {**{str(path): text for path, text in files.items()}, "screen": seen, "log": caplog.text}
    assert [place for place, text in places.items() if KEY in text or NEW_KEY in text] == []


# the messages when there is no local model


async def test_with_a_provider_the_message_names_model_and_not_connect(launch: Launch, provider: Provider) -> None:
    # Bug caught (AC21, R25, R26): the message sends the user to a setup that is done; a message sent again gets no advice;
    # an empty `/model` says nothing about what to do.
    app = await launch(ollama="empty")
    async with app.run_test(size=(120, 50)) as pilot:
        await said(pilot, app, "is not pulled — run `ollama pull qwen2.5:7b-instruct`, or run /connect to use a hosted model")
        await idle(pilot, app)
        await send(pilot, "/model")
        await said(pilot, app, "No models installed. Pull one with `ollama pull`, or run /connect to use a hosted model")
        await connect(pilot, app, pick=False)
        await send(pilot, "hi")
        await said(pilot, app, "`ollama pull qwen2.5:7b-instruct`, or run /model to pick a hosted one")
        await until(pilot, lambda: not app.port.turn_active)


async def test_a_shared_session_names_model_only_when_the_daemon_has_a_hosted_one(serve) -> None:
    # Bug caught (R26): `--shared` names `/connect`, which isn't there, or `/model` when it offers nothing.
    served = await serve([])
    served.provider.check_result = "Model fake is not pulled"
    app = AgentApp(RemotePort(served.socket, served.workspace, client_id="A"))
    port = app.port
    assert isinstance(port, RemotePort)
    async with app.run_test(size=(120, 50)) as pilot:
        await until(pilot, lambda: bool(app.port.session_id) and not app.port.switching)
        hint = "run /model to pick a hosted one"
        # an Ollama name may have a namespace, and a provider's model may be missing from its list
        for model, hosted, expected in (("fake", False, 0), ("fake", True, 1), ("mannix/llama3", True, 1), ("cloud/unlisted", True, 0), ("cloud/m1", True, 0)):
            if hosted:
                served.daemon.rt.catalog.add("cloud", FakeCatalog(["m1"]))
            port._model = model
            before, hints = notices(app).count("not pulled"), notices(app).count(hint)
            await served.daemon.host(app.port.session_id).check()
            await until(pilot, lambda before=before: notices(app).count("not pulled") > before)
            await pilot.pause(0.2)
            assert notices(app).count(hint) - hints == expected, model
        assert "/connect" not in notices(app)


# what is offered, and the look


def test_both_commands_are_offered_and_explained() -> None:
    # Bug caught (AC24, R24): a command works but `/` and `/help` don't list it.
    from src.ui.app import HELP

    assert {"connect", "disconnect"} <= set(BUILTINS) and "/connect " in HELP and "/disconnect " in HELP


async def test_the_dialogs_fit_a_small_terminal(launch: Launch, monkeypatch: pytest.MonkeyPatch) -> None:
    # Bug caught (NFR5): at 80x24 the field, the reason or the buttons are cut off.
    monkeypatch.setenv("OPENROUTER_API_KEY", KEY)
    app = await launch()
    async with app.run_test(size=(80, 24)) as pilot:
        for command, dialog in (("/connect", "ConnectPicker"), ("/connect custom", "CustomScreen"), ("/connect openrouter", "KeyScreen")):
            await begin(pilot, app, command, dialog)
            box = app.screen.children[0]
            for part in box.query("*"):
                assert not part.display or (part.region.height > 0 and box.region.contains_region(part.region)), (dialog, part)
            await pilot.press("escape")
            await idle(pilot, app)
