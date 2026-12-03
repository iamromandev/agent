"""The image eval: options, planning, skips, and the whole run through real worker processes with fake commands."""

from __future__ import annotations

import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import pytest
from core.testing.image_fakes import dry_run, fake_compare, fake_composite, fake_hf, fake_mflux
from evals.images import Tools, main, options_from_env, plan_cases

CLI = Path(__file__).resolve().parents[2]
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


def test_main_skip_prints_reason_and_exits_zero(capsys: pytest.CaptureFixture[str], tmp_path: Path) -> None:
    code = main([], discover=lambda s: "no mflux", settings_factory=lambda: None, results_dir=tmp_path)
    assert code == 0
    assert "image-eval skipped: no mflux" in capsys.readouterr().out
    assert list(tmp_path.iterdir()) == []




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




def test_run_prints_a_table_and_the_path(rig: dict[str, Any], capsys: pytest.CaptureFixture[str]) -> None:
    _run(rig)
    out = capsys.readouterr().out
    assert "case" in out and "generate" in out and "pass" in out and "images-" in out and ".json" in out
    assert "peak RSS (excl. GPU)" in out






def _reasons(rig: dict[str, Any], monkeypatch: pytest.MonkeyPatch, cases: str, only: str, code: int = 1) -> dict[str, Any]:
    monkeypatch.setenv("IMAGE_EVAL_CASES", cases)
    monkeypatch.setenv("FAKE_COMPARE_EXIT", str(code))
    monkeypatch.setenv("FAKE_COMPARE_ONLY", only)
    run_code, data = _run(rig)
    assert run_code == 1
    return {c["name"]: c for c in data["cases"]}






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






def test_missing_compare_script_raises_inside_the_case_and_is_reported(
    rig: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    rig["tools"] = _tools(**{**rig["tools"].__dict__, "compare": "/does/not/exist.py"})
    monkeypatch.setenv("IMAGE_EVAL_CASES", "masked")
    code, data = _run(rig)
    (case,) = data["cases"]
    assert code == 1 and case["result"] == "fail" and case["reason"]






def test_case_filter_runs_only_that_case(rig: dict[str, Any], monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("IMAGE_EVAL_CASES", "generate")
    _, data = _run(rig)
    assert [c["name"] for c in data["cases"]] == ["generate"]




DRIVER = """
import json, sys
from evals.images import Tools, main
tools = Tools(**json.load(open(sys.argv[1])))
code = main([], discover=lambda s: tools, settings_factory=lambda: None, results_dir=__import__("pathlib").Path(sys.argv[2]))
print("PIL" in sys.modules or "numpy" in sys.modules, file=sys.stderr)
sys.exit(code)
"""


def _driver(rig: dict[str, Any], tmp_path: Path, env: dict[str, str]) -> subprocess.Popen[str]:
    state = tmp_path / "tools.json"
    state.write_text(json.dumps(rig["tools"].__dict__))
    return subprocess.Popen(
        [sys.executable, "-c", DRIVER, str(state), str(rig["results"])],
        cwd=CLI, env={**os.environ, **env}, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
    )  # fmt: skip




def test_sigint_kills_the_worker_and_its_mflux_group_and_exits_130(rig: dict[str, Any], tmp_path: Path) -> None:
    pids = tmp_path / "pids"
    proc = _driver(rig, tmp_path, {"FAKE_MFLUX_MODE": "sleep", "FAKE_MFLUX_PIDS": str(pids), "IMAGE_EVAL_CASES": "generate"})
    try:
        for _ in range(300):
            if pids.exists() and pids.read_text().strip().count(" ") == 1:
                break
            time.sleep(0.1)
        else:
            pytest.fail("the fake mflux never started")
        mflux_pid, child_pid = _pids(pids)
        proc.send_signal(signal.SIGINT)
        proc.communicate(timeout=60)
    finally:
        if proc.poll() is None:
            proc.kill()
    assert proc.returncode == 130
    _assert_dead(mflux_pid, child_pid)
    (written,) = Path(str(rig["results"])).glob("images-*.json")
    (case,) = json.loads(written.read_text())["cases"]
    assert case["name"] == "generate" and case["result"] == "fail" and case["reason"] == "interrupted"


def _assert_dead(*pids: int) -> None:
    for pid in pids:
        for _ in range(50):
            try:
                os.kill(pid, 0)
            except ProcessLookupError:
                break
            time.sleep(0.1)
        else:
            os.kill(pid, signal.SIGKILL)
            pytest.fail(f"process {pid} survived")


def _pids(path: Path) -> tuple[int, int]:
    mflux_pid, child_pid = (int(v) for v in path.read_text().split())
    return mflux_pid, child_pid






def test_a_bad_case_timeout_is_a_usage_error() -> None:
    for value in ("abc", "0", "-5"):
        message = options_from_env({"IMAGE_EVAL_CASE_TIMEOUT": value})
        assert isinstance(message, str) and "IMAGE_EVAL_CASE_TIMEOUT" in message




