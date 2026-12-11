import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

HOOKS = Path(__file__).resolve().parent.parent


class Env:
    def __init__(self, root: Path) -> None:
        self.cwd = root / "work"
        self.cwd.mkdir()
        self.bin = root / "bin"
        self.bin.mkdir()

    def fake(self, name: str, body: str) -> None:
        """A fake program: a Python script that sees argv."""
        path = self.bin / name
        path.write_text(f"#!{sys.executable}\nimport sys, time\n{body}\n")
        path.chmod(0o755)

    def write(self, rel: str, text: str = "x\n") -> Path:
        path = self.cwd / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text)
        return path

    def run(self, script: str, tool: str, args: dict, is_error: bool = False, cwd: str | None = None,
            python: str | None = None, **env: str) -> str:
        event = {"event": "PostToolUse", "tool": tool, "args": args, "result": "ok", "is_error": is_error,
                 "session_id": "s", "cwd": cwd or str(self.cwd)}
        environ = {"PATH": f"{self.bin}{os.pathsep}/usr/bin:/bin", **env}
        done = subprocess.run([python or sys.executable, str(HOOKS / script)], input=json.dumps(event), text=True,
                              capture_output=True, env=environ, check=False, timeout=60, cwd=self.cwd)
        assert done.returncode == 0, done.stderr
        return done.stdout


@pytest.fixture
def env(tmp_path: Path) -> Env:
    return Env(tmp_path)
