from __future__ import annotations

import pytest
from core.engine.workflows.template import Scope, TemplateError, render

SCENES = {"scenes": [{"narration": "one", "image_prompt": "a"}, {"narration": "two", "image_prompt": "b"}]}


def scope(**values: object) -> Scope:
    return Scope({"folder": "workflows/reel/r1", "run": "r1", "name": "reel", "input": "cats", **values})


def test_plain_text_is_unchanged() -> None:
    assert render("no braces", scope()) == "no braces"
































def test_map_over_a_non_list_is_an_error() -> None:
    with pytest.raises(TemplateError, match=r"story\.title"):
        render({"$map": "story.title", "to": "x"}, scope(story={"title": "t"}))












