from __future__ import annotations

import pytest


@pytest.fixture(autouse=True)
def _posix_sh(monkeypatch: pytest.MonkeyPatch) -> None:
    """Terminals run $SHELL; pin it so the tests do not depend on the developer's shell."""
    monkeypatch.setenv("SHELL", "/bin/sh")
