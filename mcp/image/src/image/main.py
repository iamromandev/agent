"""The image MCP server: `generate_image`, `edit_image` and `upscale_image` on stdio (Apple Silicon, mflux)."""

from __future__ import annotations

import os
import platform
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path

from sdk.guardrails.setup import Guardrails
from sdk.tools.base import Tool

from image.clients import mflux as gen
from image.config import settings as config
from image.server import serve
from image.tools.images import EditImageTool, GenerateImageTool, UpscaleImageTool


def build_tools(guard: Guardrails, environ: Mapping[str, str] | None = None) -> Sequence[Tool]:
    """Each tool only when its own mflux command is found; none when mflux is not installed."""

    def warn(text: str) -> None:
        print(f"agent-mcp-image: {text}", file=sys.stderr)

    settings = config.load(warn, environ)
    generate = gen.find_mflux()
    edit = gen.find_mflux(command=gen.EDIT_COMMAND)
    upscale = gen.find_mflux(command=gen.UPSCALE_COMMAND)
    timeout = settings.timeout
    imager = None if generate is None else gen.MfluxGenerator(generate, settings.model, timeout, guard)
    editor = (
        None
        if edit is None
        else gen.MfluxGenerator(edit, settings.edit_model, timeout, guard, extra=gen.EDIT_EXTRA)
    )
    upscaler = (
        None
        if upscale is None
        else gen.MfluxGenerator(upscale, settings.upscale_model, timeout, guard, extra=gen.UPSCALE_EXTRA, kind="upscale")
    )
    tools: list[Tool] = []
    if imager is not None:
        tools.append(GenerateImageTool(imager))
    if editor is not None:
        tools.append(EditImageTool(editor, upscaler))
    if upscaler is not None:
        tools.append(UpscaleImageTool(upscaler))
    return tools


def _supported() -> bool:
    return sys.platform == "darwin" and platform.machine() == "arm64"


def _commands() -> list[tuple[str, str]]:
    """(tool, mflux command) for each tool the server can offer."""
    return [
        ("generate_image", gen.COMMAND),
        ("edit_image", gen.EDIT_COMMAND),
        ("upscale_image", gen.UPSCALE_COMMAND),
    ]


def _missing() -> list[str]:
    """One line for each command that is not found, with the reason."""
    why = "needs macOS on Apple Silicon" if not _supported() else f"not next to {Path(sys.executable).parent}"
    return [f"{command}: not found ({why}); {tool} is not offered" for tool, command in _commands() if gen.find_mflux(command=command) is None]


def no_tools_reason() -> str:
    return "serving no tools: " + "; ".join(_missing())


def check_text(environ: Mapping[str, str], workspace: Path) -> str:
    """What `agent-mcp-image --check` prints: the workspace, the settings in effect and what was found. The agent
    drops a server's stderr, so this is how a user learns why a server that `/mcp` shows as ready has no tools."""
    settings = config.load(lambda text: None, environ)
    lines = [
        "agent-mcp-image",
        f"workspace: {workspace}",
        f"model: {settings.model}",
        f"edit model: {settings.edit_model}",
        f"upscale model: {settings.upscale_model}",
        f"timeout: {settings.timeout:g} s",
    ]
    for tool, command in _commands():
        found = gen.find_mflux(command=command)
        lines.append(f"{command}: {found}" if found is not None else f"{command}: not found; {tool} is not offered")
    if len(_missing()) == len(_commands()):
        lines.append(no_tools_reason())
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> None:
    """The console script `agent-mcp-image`: serve on stdio, with the current folder as the workspace. `--check`
    prints what the server found and exits."""
    if "--check" in (sys.argv[1:] if argv is None else argv):
        print(check_text(os.environ, Path(os.getcwd()).resolve()))
        return

    def build(guard: Guardrails) -> Sequence[Tool]:
        tools = build_tools(guard, os.environ)
        if not tools:
            print(f"agent-mcp-image: {no_tools_reason()}", file=sys.stderr)
        return tools

    serve("image", build, no_tools_reason)


if __name__ == "__main__":
    main()
