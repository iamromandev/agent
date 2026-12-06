"""The trust store path and the SDK's data folder must agree."""

from __future__ import annotations

from pathlib import Path

import pytest
from sdk.dirs import data_dir
from src.mcp.trust import trust_store_path


@pytest.mark.parametrize("kind", ["absolute", "relative", "unset"])
def test_trust_store_path_is_inside_the_sdk_data_dir(kind: str, tmp_path: Path) -> None:
    env = {"absolute": {"XDG_DATA_HOME": str(tmp_path)}, "relative": {"XDG_DATA_HOME": "rel"}, "unset": {}}[kind]
    assert trust_store_path(env, "x.json") == data_dir(env) / "x.json"
