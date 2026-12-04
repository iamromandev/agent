"""The plugin's own settings: the process environment, then `.env` in the launch folder."""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import NamedTuple
from urllib.parse import urlsplit

from sdk.envfile import read_env
from sdk.text import escape

DEFAULT_FETCH_TIMEOUT = 15.0
DEFAULT_FETCH_MAX_BYTES = 2_000_000

_NAMES = ("AGENT_FETCH_TIMEOUT", "AGENT_FETCH_MAX_BYTES", "AGENT_SEARCH_URL")


class WebSettings(NamedTuple):
    fetch_timeout: float
    fetch_max_bytes: int
    search_url: str | None


def _shown(value: str) -> str:
    """The URL as scheme://host[:port]/path, without user details, query or fragment, escaped."""
    bare = value.split("#", 1)[0].split("?", 1)[0]
    if "//" not in bare:
        return escape(bare)
    try:
        url = urlsplit(value)
        host = url.hostname or ""
        port = f":{url.port}" if url.port else ""
    except ValueError:
        return escape(bare.rsplit("@", 1)[-1])
    if ":" in host:
        host = f"[{host}]"
    return escape(f"{url.scheme}://{host}{port}{url.path}")


def _valid(value: str) -> bool:
    try:
        url = urlsplit(value)
        return url.scheme in ("http", "https") and bool(url.hostname)
    except ValueError:
        return False


def load(root: Path, warn: Callable[[str], None], environ: Mapping[str, str] | None = None) -> WebSettings:
    """Settings with today's defaults; an invalid value is a warning and the default (search: off) is used."""
    values = read_env(root, _NAMES, environ)
    timeout = DEFAULT_FETCH_TIMEOUT
    raw = values.get("AGENT_FETCH_TIMEOUT")
    if raw is not None:
        try:
            parsed = float(raw)
        except ValueError:
            parsed = math.nan
        if math.isfinite(parsed) and parsed > 0:
            timeout = parsed
        else:
            warn(f"AGENT_FETCH_TIMEOUT must be a number greater than 0; using {DEFAULT_FETCH_TIMEOUT:g}")
    max_bytes = DEFAULT_FETCH_MAX_BYTES
    raw = values.get("AGENT_FETCH_MAX_BYTES")
    if raw is not None:
        try:
            parsed_bytes = int(raw)
        except ValueError:
            parsed_bytes = 0
        if parsed_bytes > 0:
            max_bytes = parsed_bytes
        else:
            warn(f"AGENT_FETCH_MAX_BYTES must be a whole number greater than 0; using {DEFAULT_FETCH_MAX_BYTES}")
    search_url = values.get("AGENT_SEARCH_URL", "").strip() or None
    if search_url is not None and not _valid(search_url):
        warn(f"AGENT_SEARCH_URL must be an http(s) URL with a host; web_search is off ({_shown(search_url)})")
        search_url = None
    return WebSettings(timeout, max_bytes, search_url)
