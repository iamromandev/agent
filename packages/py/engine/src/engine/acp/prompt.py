"""ACP prompt content as the text and the images of a user message."""

from __future__ import annotations

import base64
import os
import re
from collections.abc import Sequence
from pathlib import Path
from urllib.parse import unquote, urlsplit

from acp import RequestError
from acp.schema import (
    AudioContentBlock,
    EmbeddedResourceContentBlock,
    ImageContentBlock,
    ResourceContentBlock,
    TextContentBlock,
)
from sdk.images import MAX_IMAGE_BYTES, SNIFF, size_text, sniff
from sdk.provider import Image

Block = TextContentBlock | ImageContentBlock | AudioContentBlock | ResourceContentBlock | EmbeddedResourceContentBlock

_BARE = re.compile(r"[\w./-]*[\w/-]")  # a path `@path` takes without quotes (no trailing punctuation, no space)


def prompt_text(blocks: Sequence[Block], root: Path) -> str:
    """The text of `blocks`, in order. A `file:` link to something in the workspace becomes an `@path` mention, so it is
    attached under the same rules as one typed in the app; any other link is only its address. Looks at the disk (run it
    in a thread). `RequestError` for content that `initialize` does not offer."""
    text = ""
    after_link = False
    for block in blocks:
        if isinstance(block, TextContentBlock):
            if after_link and block.text and not block.text[0].isspace():
                text += " "
            text += block.text
            after_link = False
        elif isinstance(block, ResourceContentBlock):
            if text and not text[-1].isspace():
                text += " "  # a mention starts a word
            text += _mention(block.uri, root) or _address(block.uri)
            after_link = True
        elif not isinstance(block, ImageContentBlock):  # those are `prompt_images`
            raise _refused(f"{block.type} content is not supported")
    return text


def _address(uri: str) -> str:
    """`uri` as one word that cannot be read as a mention."""
    word = "".join("%20" if char.isspace() else char for char in uri)
    return f"%40{word[1:]}" if word.startswith("@") else word


def _mention(uri: str, root: Path) -> str | None:
    """The mention for a link to a file in the workspace, or None. The path the link leads to decides, after decoding,
    `..` and symlinks; its own last name is kept, so a link with a protected name is still refused as one."""
    try:
        parts = urlsplit(uri)
        if parts.scheme.lower() != "file" or parts.netloc.lower() not in ("", "localhost") or parts.query:
            return None
        path = unquote(parts.path, errors="strict")
        if not path.startswith("/") or "\0" in path:
            return None
        base = os.path.realpath(root)
        real = Path(os.path.realpath(path))
        if not real.is_relative_to(base):
            return None
        folder, name = os.path.split(path)
        named = Path(os.path.realpath(folder), name)
        inside = named if name not in ("", ".", "..") and named.is_relative_to(base) else real
        relative = inside.relative_to(base).as_posix()
    except (ValueError, OSError):  # not a URL, not UTF-8, or a path the system rejects
        return None
    if relative.startswith("~"):
        relative = f"./{relative}"  # else the home folder
    if '"' in relative or "\n" in relative:  # a mention cannot name it
        return None
    mention = f"@{relative}" if _BARE.fullmatch(relative) else f'@"{relative}"'
    where = "".join(parts.fragment.split())
    return f"{mention} (#{where})" if where else mention


def prompt_images(blocks: Sequence[Block]) -> list[Image]:
    """The images of `blocks`, in order: decoded, at most `MAX_IMAGE_BYTES` each, and of a format their bytes show
    (never the declared one). `RequestError` for any other."""
    images: list[Image] = []
    for block in blocks:
        if not isinstance(block, ImageContentBlock):
            continue
        name = f"image {len(images) + 1}"
        if len(block.data) > (MAX_IMAGE_BYTES + 2) // 3 * 4:  # before decoding: a huge value is not worth it
            raise _refused(f"{name} is too large (limit {size_text(MAX_IMAGE_BYTES)})")
        try:
            data = base64.b64decode(block.data, validate=True)
        except ValueError:
            raise _refused(f"{name} is not valid base64") from None
        if len(data) > MAX_IMAGE_BYTES:
            raise _refused(f"{name} is too large (limit {size_text(MAX_IMAGE_BYTES)})")
        if (kind := sniff(data[:SNIFF])) is None:
            raise _refused(f"{name} is not a PNG, JPEG, GIF or WebP image")
        images.append(Image(kind, data, name))
    return images


def _refused(details: str) -> RequestError:
    return RequestError.invalid_params({"details": details})
