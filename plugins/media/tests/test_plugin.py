"""The media plugin is found through the `agent.plugins` entry point."""

from __future__ import annotations

import time
from importlib.metadata import entry_points


def test_entry_point_names_the_media_plugin() -> None:
    start = time.perf_counter()
    found = {ep.name: ep.value for ep in entry_points(group="agent.plugins")}
    assert found["media"] == "media.plugin:plugin"
    assert time.perf_counter() - start < 5.0  # generous: only catches a pathological slowdown


def test_the_entry_point_loads_a_plugin_named_media() -> None:
    (ep,) = [e for e in entry_points(group="agent.plugins") if e.name == "media"]
    plugin = ep.load()
    plugin = plugin() if callable(plugin) and not hasattr(plugin, "name") else plugin
    assert plugin.name == "media"
