"""Python outline extraction (R1)."""

from __future__ import annotations

import subprocess
import sys

from core.engine.repomap.extract import extract_python


def texts(symbols) -> list[str]:
    return [s.text for s in symbols]


def test_class_function_constant_and_signature() -> None:
    out = extract_python("a.py", "class A:\n    def f(self, x: int = 3) -> str: ...\n\nMAX = 5\n")
    assert texts(out.symbols) == ["class A", "MAX"]
    assert texts(out.symbols[0].children) == ["def f(self, x: int=…) -> str"]


def test_async_function_and_imports() -> None:
    out = extract_python("a.py", "import a.b\nfrom .x import y\nfrom .. import z\nasync def g(): ...\n")
    assert texts(out.symbols) == ["async def g()"]
    assert set(out.imports) == {"a.b", ".x", ".x.y", "..", "..z"}


def test_syntax_error_gives_name_only() -> None:
    out = extract_python("a.py", "def (:\n")
    assert out.symbols == () and out.imports == ()


def test_symbols_per_file_are_capped() -> None:
    out = extract_python("a.py", "\n".join(f"def f{i}(): ..." for i in range(5000)))
    assert 0 < len(out.symbols) <= 500


def test_a_syntax_warning_is_not_shown_and_does_not_lose_the_outline() -> None:
    code = (
        "from core.engine.repomap.extract import extract_python\n"
        "out = extract_python('a.py', \"def f():\\n    x = '\\\\d'\\nX = 1\\n\")\n"
        "print([s.text for s in out.symbols])\n"
    )
    done = subprocess.run([sys.executable, "-W", "error::SyntaxWarning", "-c", code], capture_output=True, text=True, check=False)
    assert done.stdout.strip() == "['def f()', 'X']" and done.stderr == ""
