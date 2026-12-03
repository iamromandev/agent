"""VisionCheck: one answer per model, a failure counts as no vision and warns once."""

from __future__ import annotations

from core.engine.provider.vision import VisionCheck
from core.testing.fakes import FakeCatalog


async def test_a_failure_is_no_vision_with_one_warning_per_model() -> None:
    catalog = FakeCatalog(["a", "b"], fail=True)
    check = VisionCheck(catalog)
    warnings: list[str] = []
    assert await check.has("a", warnings.append) is False
    assert await check.has("a", warnings.append) is False
    assert len(warnings) == 1
    assert warnings[0].startswith("could not read the capabilities of 'a' (")
    assert warnings[0].endswith("); images are not sent")
    await check.has("b", warnings.append)
    assert len(warnings) == 2
    assert catalog.capability_calls == ["a", "a", "b"]  # a failure is not remembered: the next message asks again













