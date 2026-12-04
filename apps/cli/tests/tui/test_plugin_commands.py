"""Plugin slash commands in the app: suggestions, /help, /plugins, the host, busy, and --shared."""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Any

from cli.tui import installed_command_names
from cli.tui.app import AgentApp
from cli.tui.remote import NOT_SHARED, RemotePort
from cli.tui.widgets.status import StatusBar
from cli.tui.widgets.transcript import NoticeEntry
from sdk.plugins import CommandHost, PluginCommand
from src.plugins import LoadedCommand, PluginRow, Plugins
from src.testing.daemon import data_home, serve
from src.testing.workflow_data import reel_data, workflow
from src.workflows.loader import Workflows
from src.workflows.runs import RunIndex

from tests.tui.conftest import AppFactory, type_and_send, until
from tests.tui.test_shared_mode import _open

__all__ = ["data_home", "serve"]


def _notices(app: AgentApp) -> list[str]:
    return [e.text for e in app.query(NoticeEntry)]


def _has(app: AgentApp, text: str) -> bool:
    return any(text in n for n in _notices(app))


def _count(app: AgentApp, text: str) -> int:
    return sum(text in n for n in _notices(app))


class Demo:
    """A plugin object with a few commands whose behaviour the tests steer."""

    name = "demo"

    def __init__(self) -> None:
        self.release = asyncio.Event()
        self.reason: str | None = None

    async def hello(self, text: str, host: CommandHost) -> None:
        await host.notice("info", f"hello [{text}] turn={host.turn_active()} workflow={host.workflow_active()}")

    async def work(self, text: str, host: CommandHost) -> None:
        async def job() -> None:
            host.status("working")
            await self.release.wait()
            host.status(None)
            await host.notice("info", "job done")

        await host.notice("info", "started" if host.start(job) else "already running")

    async def boom(self, text: str, host: CommandHost) -> None:
        raise RuntimeError("bad\x1b")

    async def boom_job(self, text: str, host: CommandHost) -> None:
        async def job() -> None:
            raise ValueError("late")

        host.start(job)

    def plugins(self) -> Plugins:
        specs = [
            PluginCommand("hello", "says hello", self.hello),
            PluginCommand("work", "runs a job", self.work),
            PluginCommand("boom", "raises", self.boom),
            PluginCommand("boomjob", "job raises", self.boom_job),
        ]
        return Plugins(
            (PluginRow("demo", "installed", "loaded", (), tuple(s.name for s in specs)),),
            commands=tuple(LoadedCommand("demo", s) for s in specs),
            active=(("demo", self),),
        )

    def busy(self) -> str | None:
        return self.reason


async def test_command_is_suggested_listed_in_help_and_plugins(make_app: AppFactory) -> None:
    app = make_app(plugins=Demo().plugins())
    async with app.run_test() as pilot:
        assert ("hello", "says hello", "demo") in app._suggestion_entries()
        await type_and_send(pilot, "/help")
        await type_and_send(pilot, "/plugins")
        text = "\n".join(_notices(app))
    assert "Plugin commands:\n/hello (demo): says hello" in text
    assert "  /hello\n  /work" in text


async def test_handler_gets_the_text_and_the_host_answers(make_app: AppFactory) -> None:
    app = make_app(plugins=Demo().plugins())
    async with app.run_test() as pilot:
        await type_and_send(pilot, "/hello  there  ")
        await until(pilot, lambda: _has(app, "hello [there] turn=False workflow=False"))


async def test_unknown_without_the_plugin(make_app: AppFactory) -> None:
    app = make_app()
    async with app.run_test() as pilot:
        await type_and_send(pilot, "/hello")
        await until(pilot, lambda: _has(app, "Unknown command: /hello (try /help)"))


async def test_images_is_unknown_without_the_image_plugin(make_app: AppFactory) -> None:
    app = make_app()
    async with app.run_test() as pilot:
        await type_and_send(pilot, "/images")
        await until(pilot, lambda: _has(app, "Unknown command: /images (try /help)"))


async def test_job_sets_the_status_line_and_one_job_at_a_time(make_app: AppFactory) -> None:
    demo = Demo()
    app = make_app(plugins=demo.plugins())
    async with app.run_test() as pilot:
        status = app.query_one(StatusBar)
        await type_and_send(pilot, "/work")
        await until(pilot, lambda: status.background == "working")
        await type_and_send(pilot, "/work")
        await until(pilot, lambda: _has(app, "already running"))
        demo.release.set()
        await until(pilot, lambda: _has(app, "job done"))
        assert status.background == ""
        await type_and_send(pilot, "/work")  # the mark is cleared: a new job starts
        await until(pilot, lambda: _count(app, "started") == 2)


async def test_a_raising_handler_or_job_is_one_warning(make_app: AppFactory) -> None:
    app = make_app(plugins=Demo().plugins())
    async with app.run_test() as pilot:
        await type_and_send(pilot, "/boom")
        await type_and_send(pilot, "/boomjob")
        await until(pilot, lambda: _has(app, "boomjob failed"))
        assert _count(app, "plugin demo: boom failed: RuntimeError: bad\\x1b") == 1
        assert _count(app, "plugin demo: boomjob failed: ValueError: late") == 1


async def test_a_busy_plugin_refuses_workflows(make_app: AppFactory, tmp_path: Path) -> None:
    demo = Demo()
    demo.reason = "demo is pulling"
    app = make_app(
        plugins=demo.plugins(),
        workflows=Workflows({"reel": workflow(reel_data())}, []),
        run_index=RunIndex(tmp_path / "data" / "runs.json"),
    )
    async with app.run_test() as pilot:
        await type_and_send(pilot, "/workflow run reel x")
        await until(pilot, lambda: _has(app, "demo is pulling"))


async def test_shared_client_refuses_a_plugin_command(serve) -> None:
    served = await serve()
    app = AgentApp(RemotePort(served.socket, served.workspace, client_id="A"), plugin_command_names=frozenset({"hello"}))
    async with app.run_test() as pilot:
        await _open(app, pilot)
        await type_and_send(pilot, "/hello")
        await until(pilot, lambda: any(NOT_SHARED in t for t in _notices(app)))


def test_installed_command_names_ignores_broken_plugins() -> None:
    class Raises:
        name = "r"

        def commands(self) -> Any:
            raise RuntimeError

    class ToolsOnly:
        name = "t"

    async def run(text: str, host: Any) -> None: ...

    class Good:
        name = "g"

        def commands(self) -> Any:
            return [PluginCommand("hello", "h", run), "junk"]

    found: Any = [(None, Exception("x")), (None, Raises()), (None, ToolsOnly()), (None, Good())]
    assert installed_command_names(found) == frozenset({"hello"})


class Say:
    """One command, `say`, that hands the host whatever the test sets."""

    name = "say"

    def __init__(self) -> None:
        self.calls: list[Any] = []

    async def say(self, text: str, host: CommandHost) -> None:
        for call in self.calls:
            if call[0] == "notice":
                await host.notice(call[1], call[2])
            else:
                host.status(call[1])

    def plugins(self, busy: str | None = None) -> Plugins:
        spec = PluginCommand("say", "says", self.say)
        self.busy = lambda: busy  # type: ignore[attr-defined]
        return Plugins(
            (PluginRow("say", "installed", "loaded", (), ("say",)),), commands=(LoadedCommand("say", spec),), active=(("say", self),)
        )


async def test_notice_is_redacted_escaped_per_line_and_keeps_lines(make_app: AppFactory) -> None:
    s = Say()
    token = "ghp_" + "a1B2c3D4" * 5
    s.calls = [("notice", "info", f"key {token}"), ("notice", "info", "a\x1b[31m‮b\nsecond")]
    app = make_app(plugins=s.plugins())
    async with app.run_test() as pilot:
        await type_and_send(pilot, "/say")
        await until(pilot, lambda: _has(app, "second"))
        text = "\n".join(_notices(app))
    assert token not in text and "[redacted:github-token]" in text
    assert "a\\x1b[31m\\u202eb\nsecond" in text


async def test_notice_unknown_level_and_non_str_do_not_raise(make_app: AppFactory) -> None:
    s = Say()
    s.calls = [("notice", "loud", "odd level"), ("notice", "info", 42)]
    app = make_app(plugins=s.plugins())
    async with app.run_test() as pilot:
        await type_and_send(pilot, "/say")
        await until(pilot, lambda: _has(app, "42"))
        assert _has(app, "odd level")


async def test_failing_redactor_withholds_the_notice(make_app: AppFactory, monkeypatch: Any) -> None:
    s = Say()
    s.calls = [("notice", "info", "secret stuff")]
    app = make_app(plugins=s.plugins())

    def boom(self: Any, text: str) -> Any:
        raise RuntimeError

    monkeypatch.setattr(type(app.guard.redactor), "redact", boom)
    async with app.run_test() as pilot:
        await type_and_send(pilot, "/say")
        await until(pilot, lambda: _has(app, "plugin say: notice withheld (redaction failed)"))
        assert not _has(app, "secret stuff")


async def test_status_is_one_escaped_cut_line_and_blank_clears(make_app: AppFactory) -> None:
    s = Say()
    s.calls = [("status", "a\r\nb\x1b  c" + "x" * 300)]
    app = make_app(plugins=s.plugins())
    async with app.run_test() as pilot:
        status = app.query_one(StatusBar)
        await type_and_send(pilot, "/say")
        await until(pilot, lambda: status.background != "")
        assert status.background.startswith("a b\\x1b c") and len(status.background) <= 100
        s.calls = [("status", " \n ")]
        await type_and_send(pilot, "/say")
        await until(pilot, lambda: status.background == "")


async def test_busy_reason_is_one_cut_escaped_line(make_app: AppFactory, tmp_path: Path) -> None:
    reason = "pulling\n\x1b[31m" + "y" * 400
    app = make_app(
        plugins=Say().plugins(busy=reason),
        workflows=Workflows({"reel": workflow(reel_data())}, []),
        run_index=RunIndex(tmp_path / "data" / "runs.json"),
    )
    async with app.run_test() as pilot:
        await type_and_send(pilot, "/workflow run reel x")
        await until(pilot, lambda: _has(app, "pulling \\x1b[31m"))
        shown = next(n for n in _notices(app) if "pulling" in n)
    assert "\n" not in shown and len(shown) <= 200 + 10
