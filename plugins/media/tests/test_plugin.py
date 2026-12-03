"""The media plugin is found through the `agent.plugins` entry point."""

from __future__ import annotations

import time

from src.plugins import discover


def test_real_discovery_finds_media_quickly() -> None:
    start = time.perf_counter()
    found = discover()
    names = [getattr(p, "name", None) for _, p in found]
    assert "media" in names
    assert time.perf_counter() - start < 5.0  # generous: only catches a pathological slowdown
