"""The `/images` command: the models' state, the background warm-up and its cancel (through `CommandHost` only)."""

from __future__ import annotations

import asyncio

from sdk.plugins import CommandHost
from sdk.text import escape

from image.commands.pull import NOT_INSTALLED, ROLES, ImagePuller, Role, format_status

USAGE = "usage: /images [pull [gen|edit|upscale] | cancel]"
WORKFLOW_RUNNING = "a workflow is running: /images pull waits until it ends (/images and /images cancel still work)"

_CHOICES: dict[str, tuple[Role, ...]] = {
    "": ROLES,
    "gen": ("generate",),
    "edit": ("edit",),
    "upscale": ("upscale",),
}


async def run(puller: ImagePuller | None, text: str, host: CommandHost) -> None:
    """Status, pull and cancel. Allowed at any time: a pull is its own background job and touches no history."""
    if puller is None or not puller.installed:
        await host.notice("info", NOT_INSTALLED)
        return
    words = text.split()
    if not words:
        await host.notice("info", format_status(puller.status(), puller.pulling))
        return
    if words[0] == "cancel" and len(words) == 1:
        if not await puller.cancel():
            await host.notice("info", "no image pull is running")
        return
    roles = _CHOICES.get(words[1] if len(words) == 2 else "") if words[0] == "pull" and len(words) <= 2 else None
    if roles is None:
        await host.notice("warn", USAGE)
        return
    if host.workflow_active():
        await host.notice("warn", WORKFLOW_RUNNING)
        return
    if puller.busy:
        await host.notice("warn", "an image pull is already running")
        return
    puller.reserve()
    pull = puller

    def progress(line: str) -> None:
        host.status(f"images: {line[:80]}" if line else None)

    async def job() -> None:
        try:
            await pull.pull(roles, host.notice, progress)
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            await host.notice("warn", f"image pull failed: {escape(str(exc)[:200])}")
        finally:
            host.status(None)

    try:
        started = host.start(job)
    except BaseException:
        puller.release()
        raise
    if not started:
        puller.release()
        await host.notice("warn", "an image pull is already running")
