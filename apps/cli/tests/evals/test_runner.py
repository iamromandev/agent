"""The runner: options, reachability, isolation (AC3), timeout and errors (AC6)."""

from __future__ import annotations

from pathlib import Path

import pytest
from engine.config.settings import Settings
from evals.runner import Options, run_all


def _settings() -> Settings:
    return Settings()


def _snapshot(root: Path) -> dict[str, tuple[bool, float]]:
    return {str(p.relative_to(root)): (p.is_dir(), p.stat().st_mtime_ns) for p in root.rglob("*")}


# options


# reachable


# run_task


# run_all


async def test_an_interrupted_run_is_kept_in_the_given_list() -> None:
    class Stop:
        model = "x"
        context_window = 10

        def stream(self, messages: object, tools: object) -> object:
            raise KeyboardInterrupt

    into: list = []
    with pytest.raises(KeyboardInterrupt):
        await run_all(Options(runs=1, tasks=("find",), timeout=30), lambda: Stop(), _settings(), into)  # ty: ignore[invalid-argument-type]
    assert len(into) == 1
    assert into[0].error == "interrupted"
    assert not into[0].passed
