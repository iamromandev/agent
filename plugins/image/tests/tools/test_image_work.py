"""generate_image and edit_image tell a workflow's estimate their cost: pixels x steps."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
from sdk.guardrails.setup import Guardrails
from sdk.tools.base import ToolContext

from image.clients.mflux import MfluxGenerator
from image.tools.images import EditImageTool, GenerateImageTool


@pytest.fixture
def generator(tmp_path: Path) -> MfluxGenerator:
    return MfluxGenerator(tmp_path / "mflux", "x/y", 1, Guardrails.off(tmp_path))


@pytest.fixture
def ctx(tmp_path: Path) -> ToolContext:
    return ToolContext(tmp_path, 5.0)


@pytest.mark.parametrize(
    ("args", "amount"),
    [
        ({"width": 576, "height": 1024}, 576 * 1024 * 9),
        ({}, 1024 * 1024 * 9),
        ({"width": 0, "height": "x", "steps": True}, 1024 * 1024 * 9),
        ({"width": 256, "height": 256, "steps": 2}, 256 * 256 * 2),
    ],
)
def test_generate_image_work(generator: MfluxGenerator, ctx: ToolContext, args: dict[str, Any], amount: int) -> None:
    assert GenerateImageTool(generator).work(args, ctx) == (float(amount), 4.24e-5)


def test_edit_image_work_defaults_to_4_steps_and_takes_pasted_images(generator: MfluxGenerator, ctx: ToolContext) -> None:
    tool = EditImageTool(generator)
    assert tool.work({}, ctx) == (float(1024 * 1024 * 4), 7.0e-5)
    assert tool.takes_pasted is True
