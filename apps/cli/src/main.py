import importlib.metadata
from pathlib import Path
from typing import Any

import typer
from typer.core import TyperGroup

from src.commands.acp import acp_command
from src.commands.export import export_command
from src.commands.health import app as health_app
from src.commands.run import PICK, RootOptions, RunCommand, run_command


class _OptionalResumeValue(TyperGroup):
    """Typer 0.29 has no option with an optional value (`is_flag`/`flag_value` are ignored on a
    `str` option), so `--resume` followed by nothing or by another option becomes `--resume=PICK`."""

    def parse_args(self, ctx: Any, args: list[str]) -> list[str]:
        fixed: list[str] = []
        i = 0
        while i < len(args):
            arg = args[i]
            if arg == "--" or not arg.startswith("-"):  # the root options end at `--` or the subcommand name
                fixed.extend(args[i:])
                break
            nxt = args[i + 1] if i + 1 < len(args) else None
            if arg == "--model" and nxt is not None:  # its value is not a subcommand name either
                fixed.extend((arg, nxt))
                i += 2
            elif arg == "--resume" and nxt is not None and not nxt.startswith("-") and nxt not in self.commands:
                fixed.extend((arg, nxt))  # its value, not a subcommand name
                i += 2
            else:
                fixed.append(f"--resume={PICK}" if arg == "--resume" else arg)
                i += 1
        return super().parse_args(ctx, fixed)


app = typer.Typer(name="agent", help="Agent command-line client.", no_args_is_help=False, cls=_OptionalResumeValue)
app.add_typer(health_app, name="health")
app.command("run", cls=RunCommand)(run_command)
app.command("export")(export_command)
app.command("acp")(acp_command)


def _version(value: bool) -> None:
    if value:
        typer.echo(importlib.metadata.version("agent-cli"))
        raise typer.Exit()


@app.callback(invoke_without_command=True)
def root(
    ctx: typer.Context,
    version: bool = typer.Option(False, "--version", callback=_version, is_eager=True, help="Print the version"),
    continue_: bool = typer.Option(False, "--continue", help="Resume the latest session for this folder"),
    resume: str | None = typer.Option(None, "--resume", help="Resume a session by id (no value: pick from a list)"),
    model: str | None = typer.Option(None, "--model", help="Ollama model for this launch (not saved)"),
    shared: bool = typer.Option(
        False, "--shared", help="Open the session in this folder's daemon, shared with other --shared clients (starts it)"
    ),
) -> None:
    """Agent command-line client. Run without a command to open the coding agent."""
    if ctx.invoked_subcommand is not None:  # `run` and the other subcommands read the root options from here
        ctx.obj = RootOptions(continue_=continue_, resume=resume, model=model, shared=shared)
    if ctx.invoked_subcommand is None:
        from engine.runtime import StartChoice  # UI-free: Textual is not needed for `health` or `--help`

        if model is not None and not model.strip():
            raise typer.BadParameter("give a model name", param_hint="--model")
        if continue_ and resume is not None:
            raise typer.BadParameter("use either --continue or --resume")
        if continue_:
            start = StartChoice("continue")
        elif resume is None:
            start = StartChoice("new")
        elif resume == PICK:
            start = StartChoice("pick")
        else:
            start = StartChoice("resume", resume)
        chosen = model.strip() if model else None
        from src.ui import run  # lazy: Textual is not needed for `health` or `--help`

        if code := run(Path.cwd(), start, model=chosen, shared=shared):
            raise typer.Exit(code)  # e.g. 128 + the signal that ended it


@app.command("serve")
def serve_command(
    workspace: Path | None = typer.Option(None, "--workspace", help="The folder to serve (default: this one)"),
) -> None:
    """Run the shared-session daemon for this folder in the foreground (logs to stderr)."""
    import engine.server.serve as served

    if code := served.serve(workspace if workspace is not None else Path.cwd()):
        raise typer.Exit(code)


@app.command("stop")
def stop_command() -> None:
    """Stop the shared-session daemon of this folder."""
    import engine.server.serve as served
    from engine.server.paths import RunDirError

    try:
        running = served.stop(Path.cwd())
    except RunDirError as exc:
        typer.echo(f"agent stop: {exc}", err=True)
        raise typer.Exit(1) from None
    if not running:
        typer.echo("no agent daemon for this folder")


def main() -> None:
    app()
