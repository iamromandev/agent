"""The `image` plugin: `generate_image`, `edit_image`, `upscale_image` and `/images` (the `image` extra, Apple Silicon)."""

from __future__ import annotations

from collections.abc import Sequence

from sdk.plugins import CommandHost, PluginCommand, PluginContext
from sdk.tools.base import Tool

from image.clients import mflux as gen
from image.commands import images as command
from image.commands.pull import HF_COMMAND, ImagePuller
from image.config import settings as config
from image.tools.images import EditImageTool, GenerateImageTool, UpscaleImageTool

BUSY = "an image pull is running (/images cancel stops it)"


class ImagePlugin:
    name = "image"

    def __init__(self) -> None:
        self.puller: ImagePuller | None = None

    def tool_types(self) -> Sequence[type[Tool]]:
        return (GenerateImageTool, EditImageTool, UpscaleImageTool)

    def tools(self, ctx: PluginContext) -> Sequence[Tool]:
        """Each tool only when its own mflux command is found; none when the extra is missing."""
        settings = config.load(ctx.root, ctx.warn)
        generate = gen.find_mflux()
        edit = gen.find_mflux(command=gen.EDIT_COMMAND)
        upscale = gen.find_mflux(command=gen.UPSCALE_COMMAND)
        timeout, guard = settings.timeout, ctx.guard
        imager = None if generate is None else gen.MfluxGenerator(generate, settings.model, timeout, guard)
        editor = (
            None
            if edit is None
            else gen.MfluxGenerator(edit, settings.edit_model, timeout, guard, extra=gen.EDIT_EXTRA)
        )
        upscaler = (
            None
            if upscale is None
            else gen.MfluxGenerator(
                upscale, settings.upscale_model, timeout, guard, extra=gen.UPSCALE_EXTRA, kind="upscale"
            )
        )
        puller = ImagePuller(
            {"generate": imager, "edit": editor, "upscale": upscaler}, gen.find_mflux(command=HF_COMMAND), guard
        )
        self.puller = puller
        tools: list[Tool] = []
        if imager is not None:
            tools.append(GenerateImageTool(imager, puller))
        if editor is not None:
            tools.append(EditImageTool(editor, puller, upscaler))
        if upscaler is not None:
            tools.append(UpscaleImageTool(upscaler, puller))
        return tools

    def commands(self) -> Sequence[PluginCommand]:
        async def images(text: str, host: CommandHost) -> None:
            await command.run(self.puller, text, host)

        return (PluginCommand("images", "image models: status, pull, cancel", images),)

    def busy(self) -> str | None:
        return BUSY if self.puller is not None and self.puller.busy else None

    async def close(self) -> None:
        if self.puller is not None:
            await self.puller.cancel()  # it may be downloading, and its mflux must not outlive the run

    def kill(self) -> None:
        if self.puller is not None:
            self.puller.kill_all()


plugin = ImagePlugin()
