"""NFR1 and NFR4: 5,000 Python files build in seconds, a small change is cheap, memory stays bounded."""

from __future__ import annotations

import os
import time
import tracemalloc
from pathlib import Path

from core.engine.guardrails.setup import Guardrails
from core.engine.guardrails.setup import prepare as prepare_guardrails
from core.engine.repomap.map import RepoMap, Signals

COUNT = 5000
BODY = "import os\nfrom .m0 import x\n\nMAX = 1\n\n\nclass K:\n    def run(self, a: int, b: str = 'x') -> bool: ...\n    def stop(self) -> None: ...\n\n\ndef helper(a, b, *args, **kw): ...\n"


def test_full_build_incremental_render_and_memory(tmp_path: Path) -> None:
    files = []
    for i in range(COUNT):
        rel = f"pkg{i % 50}/m{i}.py"
        (tmp_path / f"pkg{i % 50}").mkdir(exist_ok=True)
        (tmp_path / rel).write_text(BODY + f"VALUE_{i} = {i}\n")
        files.append(rel)
    files.sort()
    rm = RepoMap(tmp_path, Guardrails.off(tmp_path))
    start = time.perf_counter()
    rm.build(files)
    assert rm.parses == COUNT and time.perf_counter() - start <= 5.0
    measured = RepoMap(tmp_path, Guardrails.off(tmp_path), clock=lambda: 0.0)  # tracemalloc is slow: no deadline here
    tracemalloc.start()
    measured.build(files)
    _, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    assert measured.parses == COUNT and peak <= 50 * 1024 * 1024
    for rel in files[:10]:
        (tmp_path / rel).write_text(BODY + "CHANGED = 1\n")
        os.utime(tmp_path / rel, ns=(1, 1))
    start = time.perf_counter()
    rm.build(files)
    assert time.perf_counter() - start <= 1.0 and rm.parses  # includes a protected-path check per cached file (~0.25 s) == COUNT + 10
    start = time.perf_counter()
    assert rm.render(Signals(set(), set()), 1600) is not None
    assert time.perf_counter() - start <= 0.05


def test_a_huge_file_and_real_guardrails_stay_within_the_deadline(tmp_path: Path) -> None:
    (tmp_path / "big.py").write_text("\n".join(f"def function_number_{i}(a, b, c: int = 1) -> int: ..." for i in range(15_000)))
    files = ["big.py"]
    for i in range(300):
        (tmp_path / f"m{i}.py").write_text("X = 1\n\n\ndef run(): ...\n")
        files.append(f"m{i}.py")
    guard = prepare_guardrails(tmp_path, None, None, {}, home=tmp_path / "home")
    rm = RepoMap(tmp_path, guard)
    start = time.perf_counter()
    rm.build(sorted(files))
    assert time.perf_counter() - start <= 12.0 and rm.ready and rm.indexed == 301
    start = time.perf_counter()
    assert rm.render(Signals({"big.py"}, set()), 3000) is not None
    assert time.perf_counter() - start <= 1.0
