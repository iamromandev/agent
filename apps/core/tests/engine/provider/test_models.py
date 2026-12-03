from __future__ import annotations

import pytest
from core.engine.provider.models import launch_model, pick_launch_model
from core.testing.fakes import FakeCatalog


@pytest.mark.parametrize("bad", [{"a": 1}])
def test_a_project_key_that_is_not_a_string_falls_back_with_a_warning(bad: object) -> None:
    model, warnings = pick_launch_model(None, None, bad, "d", ["a"])
    assert model == "d"
    assert len(warnings) == 1


# launch_model


class Cfg:
    """The bits of Settings that launch_model reads."""

    def __init__(self, model: str = "default", num_ctx: int = 8192, explicit: bool = False) -> None:
        self.model = model
        self.num_ctx = num_ctx
        self.model_fields_set = {"model"} if explicit else set()




async def launch_notices(cfg: Cfg, flag: str | None, project: object, catalog: FakeCatalog) -> tuple[str, int, list[str], list[str]]:
    notices: list[str] = []
    model, window, warnings = await launch_model(cfg, flag, {"model": project}, catalog, notices=notices)
    return model, window, warnings, notices




