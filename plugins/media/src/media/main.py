"""The `media` plugin: `speak` and `assemble_video` (the `media` extra, Apple Silicon only)."""

from __future__ import annotations

from collections.abc import Sequence

from sdk.plugins import PluginContext
from sdk.tools.base import Tool

from media.tools import core as media
from media.tools.media import AssembleVideoTool, SpeakTool


class MediaPlugin:
    name = "media"

    def tool_types(self) -> Sequence[type[Tool]]:
        return (SpeakTool, AssembleVideoTool)

    def tools(self, ctx: PluginContext) -> Sequence[Tool]:
        """Each tool only when its engine is found; none when the extra is missing."""
        tools: list[Tool] = []
        if media.find_speech() is not None:
            tools.append(SpeakTool(ctx.settings.speech_model, ctx.settings.speech_timeout, ctx.guard))
        ffmpeg = media.find_ffmpeg()
        helper = media.MEDIA_HELPER
        if ffmpeg is not None and helper is not None and helper.is_file():
            tools.append(AssembleVideoTool(ffmpeg, ctx.settings.video_timeout, ctx.guard))
        return tools


plugin = MediaPlugin()
