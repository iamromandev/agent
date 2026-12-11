"""The image eval: options, planning, skips, and the whole run through real worker processes with fake commands."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from evals.images import Tools, main, options_from_env, plan_cases

# Imported through importorskip, not `from image ...`: the image extra exists only on Apple Silicon, so ty on
# Linux CI could not resolve a static import (the tests are skipped there anyway).
image_testing = pytest.importorskip("image.testing")
dry_run, fake_compare, fake_composite = image_testing.dry_run, image_testing.fake_compare, image_testing.fake_composite
fake_hf, fake_mflux = image_testing.fake_hf, image_testing.fake_mflux

GEN, EDIT = "mflux-generate-z-image-turbo", "mflux-generate-flux2-edit"


def _tools(**over: Any) -> Tools:
    base: dict[str, Any] = {
        "generate": "/bin/gen", "edit": "/bin/edit", "hf": "/bin/hf", "helper": "/h.py", "compare": "/c.py",
        "generate_model": "x/gen", "edit_model": "x/edit", "timeout": 60.0,
    }  # fmt: skip
    return Tools(**{**base, **over})


def _cache(hub: Path, *models: str) -> None:
    for model in models:
        snap = hub / f"models--{model.replace('/', '--')}" / "snapshots" / "abc"
        snap.mkdir(parents=True, exist_ok=True)
        (snap / "weights").write_bytes(b"x")


# options


def test_options_filter_keeps_canonical_order() -> None:
    opts = options_from_env({"IMAGE_EVAL_CASES": "masked, generate", "IMAGE_EVAL_DOWNLOAD": "1", "IMAGE_EVAL_KEEP": "1"})
    assert not isinstance(opts, str)
    assert opts.cases == ("generate", "masked") and opts.download and opts.keep


# plan_cases


def test_plan_skips_uncached_edit_model_and_pull() -> None:
    opts = options_from_env({})
    assert not isinstance(opts, str)
    plan = dict(plan_cases(opts, _tools(), lambda m: m == "x/gen"))
    assert plan == {
        "pull": "model not downloaded",
        "generate": None,
        "edit": "model not downloaded",
        "masked": "model not downloaded",
    }


# main with a skip


# full runs with fake commands


@pytest.fixture
def rig(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
    folder = tmp_path / "bin"
    folder.mkdir()
    hub = tmp_path / "hub"
    _cache(hub, "x/gen", "x/edit")
    monkeypatch.setenv("HF_HUB_CACHE", str(hub))
    for name in ("FAKE_MFLUX_MODE", "FAKE_COMPARE_EXIT", "IMAGE_EVAL_CASES", "IMAGE_EVAL_KEEP", "IMAGE_EVAL_DOWNLOAD"):
        monkeypatch.delenv(name, raising=False)
    tools = _tools(
        generate=str(fake_mflux(folder, GEN)),
        edit=str(fake_mflux(folder, EDIT)),
        hf=str(fake_hf(folder, dry_run([]))),
        helper=str(fake_composite(folder)),
        compare=str(fake_compare(folder)),
    )
    return {"tools": tools, "hub": hub, "results": tmp_path / "results", "folder": folder}


def _run(rig: dict[str, Any], **kwargs: Any) -> tuple[int, dict]:
    results: Path = rig["results"]
    code = main([], discover=lambda s: rig["tools"], settings_factory=lambda: None, results_dir=results, **kwargs)
    files = sorted(results.glob("images-*.json")) if results.exists() else []
    return code, (json.loads(files[-1].read_text()) if files else {})


def test_the_compare_gets_the_modes_and_the_region_columns(
    rig: dict[str, Any], monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    dump = tmp_path / "compare.jsonl"
    monkeypatch.setenv("FAKE_COMPARE_DUMP", str(dump))
    monkeypatch.setenv("IMAGE_EVAL_CASES", "generate,edit,masked")
    code, _ = _run(rig)
    assert code == 0
    calls = [json.loads(line) for line in dump.read_text().splitlines()]
    assert [c[0] for c in calls] == ["varied", "changed", "same", "changed"]
    assert calls[0][1].endswith("gen.png")
    assert calls[1][1].endswith("gen.png") and calls[1][2].endswith("edit.png") and calls[1][3] == "256"
    assert calls[2][1].endswith("gen.png") and calls[2][2].endswith("masked.png") and calls[2][3] == "136"
    assert calls[3][3] == "120" and calls[3][4] == str(int(120 * 256 * 0.05))
    assert int(calls[1][4]) > 0
