"""`agent acp`: serve the agent to an editor over the Agent Client Protocol, on stdin and stdout."""

from __future__ import annotations

import typer

from src.commands.run import RootOptions


def acp_command(
    ctx: typer.Context,
    model: str | None = typer.Option(None, "--model", help="Model for this editor's chats (overrides AGENT_MODEL and the project)."),
) -> None:
    """Serve the agent to an editor (Zed and others) over the Agent Client Protocol. The editor starts this command and
    talks to it on stdin and stdout; it ends when the editor closes stdin."""
    root = ctx.obj if isinstance(ctx.obj, RootOptions) else RootOptions()
    if root.shared:
        raise typer.BadParameter("agent acp cannot attach to --shared", param_hint="--shared")
    if root.continue_:
        raise typer.BadParameter("agent acp opens the sessions the editor asks for", param_hint="--continue")
    if root.resume is not None:
        raise typer.BadParameter("agent acp opens the sessions the editor asks for", param_hint="--resume")
    model = model if model is not None else root.model
    if model is not None and not model.strip():
        raise typer.BadParameter("give a model name", param_hint="--model")
    from engine.acp.serve import serve  # lazy: no other command needs the protocol's library

    if code := serve(model.strip() if model else None):
        raise typer.Exit(code)
