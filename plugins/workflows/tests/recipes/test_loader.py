from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from workflows_plugin.recipes.loader import FORBIDDEN_TOOLS, load_workflows


def reel(**over: Any) -> dict[str, Any]:
    data: dict[str, Any] = {
        "description": "make a reel",
        "input": {"description": "the topic"},
        "steps": [
            {
                "id": "story",
                "kind": "model",
                "prompt": "Write scenes about {input}",
                "schema": {
                    "type": "object",
                    "properties": {"scenes": {"type": "array", "items": {"type": "object"}}},
                    "required": ["scenes"],
                },
            },
            {
                "id": "pic",
                "kind": "each",
                "over": "story.scenes",
                "tool": "generate_image",
                "args": {"prompt": "{item.image_prompt}", "path": "{folder}/s{index}.png"},
            },
            {
                "id": "video",
                "kind": "tool",
                "tool": "assemble_video",
                "args": {
                    "path": "{folder}/reel.mp4",
                    "scenes": {"$map": "story.scenes", "to": {"image": "{folder}/s{index}.png"}},
                },
            },
        ],
    }
    data.update(over)
    return data


@pytest.fixture
def dirs(tmp_path: Path) -> dict[str, Path]:
    made = {
        "ws": tmp_path / "ws",
        "builtin": tmp_path / "builtin",
        "config": tmp_path / "config",
    }
    made["ws"].mkdir()
    made["builtin"].mkdir()
    (made["config"] / "agent" / "workflows").mkdir(parents=True)
    (made["ws"] / ".agent" / "workflows").mkdir(parents=True)
    return made


def put(folder: Path, name: str, data: Any) -> Path:
    path = folder / f"{name}.json"
    path.write_text(data if isinstance(data, str) else json.dumps(data))
    return path


def load(dirs: dict[str, Path]):
    return load_workflows(dirs["ws"], {"XDG_CONFIG_HOME": str(dirs["config"])}, builtin=dirs["builtin"])


def project(dirs: dict[str, Path]) -> Path:
    return dirs["ws"] / ".agent" / "workflows"


def test_step_count_is_between_1_and_20(dirs: dict[str, Path]) -> None:
    put(project(dirs), "none", reel(steps=[]))
    many = [{"id": f"t{i}", "kind": "tool", "tool": "speak", "args": {}} for i in range(21)]
    put(project(dirs), "many", reel(steps=many))

    found = load(dirs)

    assert found.items == {}
    assert len(found.warnings) == 2


# --- AC2: structure ---------------------------------------------------------------------------


def only_warning(dirs: dict[str, Path], data: dict[str, Any]) -> str:
    put(project(dirs), "bad", data)
    found = load(dirs)
    assert "bad" not in found.items
    assert len(found.warnings) == 1
    return found.warnings[0]


def test_placeholder_of_a_later_model_step_is_an_error(dirs: dict[str, Path]) -> None:
    data = reel()
    data["steps"].insert(
        1, {"id": "second", "kind": "model", "prompt": "{second}", "schema": {"type": "object"}}
    )

    assert "unknown name 'second'" in only_warning(dirs, data)


def test_missing_description_is_an_error(dirs: dict[str, Path]) -> None:
    data = reel()
    del data["description"]

    assert "description" in only_warning(dirs, data)


# --- AC3: forbidden tools --------------------------------------------------------------------


def test_bash_is_not_allowed_in_a_workflow(dirs: dict[str, Path]) -> None:
    assert "bash" in FORBIDDEN_TOOLS
    data = reel()
    data["steps"][2]["tool"] = "bash"

    assert "not allowed in a workflow" in only_warning(dirs, data)


def test_a_deeply_nested_recipe_is_one_warning_and_a_valid_one_still_loads(dirs: dict[str, Path]) -> None:
    deep: Any = "x"
    for _ in range(800):
        deep = {"a": deep}
    bad = reel()
    bad["steps"][1]["args"] = {"path": "{folder}/a.png", "prompt": deep}
    put(project(dirs), "bad", bad)
    put(project(dirs), "good", reel())

    loaded = load(dirs)

    assert "good" in loaded.items and "bad" not in loaded.items
    assert len(loaded.warnings) == 1 and "bad.json" in loaded.warnings[0]
