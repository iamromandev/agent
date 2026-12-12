"""The media MCP server: `speak` and `assemble_video` on stdio (Apple Silicon, mlx-audio, misaki and ffmpeg)."""

from __future__ import annotations

import os
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path

from sdk.guardrails.setup import Guardrails
from sdk.tools.base import Tool

from media.config import settings as config
from media.server import serve
from media.tools import core as media
from media.tools.media import AssembleVideoTool, SpeakTool


def build_tools(guard: Guardrails, environ: Mapping[str, str] | None = None) -> Sequence[Tool]:
    """Each tool only when its engine is found; none when the extras are missing."""

    def warn(text: str) -> None:
        print(f"agent-mcp-media: {text}", file=sys.stderr)

    settings = config.load(warn, environ)
    tools: list[Tool] = []
    if media.find_speech() is not None:
        tools.append(SpeakTool(settings.speech_model, settings.speech_timeout, guard))
    ffmpeg = media.find_ffmpeg()
    helper = media.MEDIA_HELPER
    if ffmpeg is not None and helper is not None and helper.is_file():
        tools.append(AssembleVideoTool(ffmpeg, settings.video_timeout, guard))
    return tools


def _missing() -> list[str]:
    """One line for each tool whose engine is not found, with the reason."""
    lines: list[str] = []
    if media.find_speech() is None:
        lines.append(
            "speak: not offered (needs macOS on Apple Silicon with mlx-audio and misaki installed: "
            "uv sync --directory apps/cli --extra media)"
        )
    helper = media.MEDIA_HELPER
    if media.find_ffmpeg() is None or helper is None or not helper.is_file():
        lines.append(
            "assemble_video: not offered (needs macOS on Apple Silicon with imageio-ffmpeg and the media helper "
            "installed: uv sync --directory apps/cli --extra media)"
        )
    return lines


def no_tools_reason() -> str:
    return "serving no tools: " + "; ".join(_missing())


def check_text(environ: Mapping[str, str], workspace: Path) -> str:
    """What `agent-mcp-media --check` prints: the workspace, the settings in effect and what was found. The agent
    drops a server's stderr, so this is how a user learns why a server that `/mcp` shows as ready has no tools."""
    settings = config.load(lambda text: None, environ)
    lines = [
        "agent-mcp-media",
        f"workspace: {workspace}",
        f"speech model: {settings.speech_model}",
        f"speech timeout: {settings.speech_timeout:g} s",
        f"video timeout: {settings.video_timeout:g} s",
        f"speech engine: {media.find_speech() or 'not found'}",
        f"ffmpeg: {media.find_ffmpeg() or 'not found'}",
        f"media helper: {media.MEDIA_HELPER or 'not found'}",
        *_missing(),
    ]
    if len(_missing()) == 2:
        lines.append(no_tools_reason())
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> None:
    """The console script `agent-mcp-media`: serve on stdio, with the current folder as the workspace. `--check`
    prints what the server found and exits."""
    if "--check" in (sys.argv[1:] if argv is None else argv):
        print(check_text(os.environ, Path(os.getcwd()).resolve()))
        return

    def build(guard: Guardrails) -> Sequence[Tool]:
        tools = build_tools(guard, os.environ)
        if not tools:
            print(f"agent-mcp-media: {no_tools_reason()}", file=sys.stderr)
        return tools

    serve("media", build, no_tools_reason)


if __name__ == "__main__":
    main()
