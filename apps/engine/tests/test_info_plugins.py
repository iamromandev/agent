"""`/plugins` text and the daemon's `info/plugins` route."""

from __future__ import annotations

from src import info
from src.plugins import PluginRow, Plugins


def test_summary_lists_rows_with_tools_then_warnings() -> None:
    plugins = Plugins(
        (PluginRow("demo", "builtin", "loaded", ("speak", "assemble_video"), ("hello", "pull")), PluginRow("x\x1b", "installed", "off: settings")),
        (),
        ("plugin y failed: ValueError: bad",),
    )
    lines = info.plugins_summary(plugins).split("\n")
    assert lines[0] == "demo (builtin) loaded" and lines[1:5] == ["  speak", "  assemble_video", "  /hello", "  /pull"]
    assert lines[5].startswith("x") and "\x1b" not in lines[5] and lines[5].endswith("(installed) off: settings")
    assert lines[-1] == "plugin y failed: ValueError: bad"


def test_summary_without_plugins() -> None:
    assert info.plugins_summary(Plugins.empty()) == "No plugins."
