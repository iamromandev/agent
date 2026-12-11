"""Shared input handling for the PostToolUse hook scripts (stdlib only, Python 3.9 or newer)."""

from __future__ import annotations

import fnmatch
import json
import os
import shutil
import signal
import stat
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

EDIT_TOOLS = ("write", "edit", "multi_edit")
MAX_FILE_BYTES = 2 * 1024 * 1024
SKIP_SEGMENTS = (".agent", ".git")
PROTECTED_NAMES = (".env", ".env.*", "*.pem", "*.key", "id_rsa*", "id_ed25519*", "id_ecdsa*")
PROTECTED_EXCEPT = (".env.example", ".env.sample", ".env.template")


@dataclass(frozen=True)
class Target:
    path: Path  # resolved
    rel: str  # relative to cwd


def find_program(name: str) -> str | None:
    """Look a program up on the absolute entries of PATH only (never the workspace)."""
    entries = [e for e in os.environ.get("PATH", "").split(os.pathsep) if e and os.path.isabs(e)]
    return shutil.which(name, path=os.pathsep.join(entries)) if entries else None


def _protected_name(name: str) -> bool:
    low = name.lower()
    if low in PROTECTED_EXCEPT:
        return False
    return any(fnmatch.fnmatchcase(low, pattern) for pattern in PROTECTED_NAMES)


def _agent_folders() -> list[Path]:
    home = Path.home()
    config = os.environ.get("XDG_CONFIG_HOME")
    data = os.environ.get("XDG_DATA_HOME")
    bases = [
        Path(config) if config and os.path.isabs(config) else home / ".config",
        Path(data) if data and os.path.isabs(data) else home / ".local" / "share",
    ]
    return [(base / "agent").resolve() for base in bases]


def read_event() -> dict | None:
    """The event on stdin, or None when the hook has nothing to do."""
    try:
        event = json.loads(sys.stdin.read())
    except ValueError:
        return None
    if not isinstance(event, dict):
        return None
    if event.get("tool") not in EDIT_TOOLS or event.get("is_error"):
        return None
    if not isinstance(event.get("cwd"), str) or not isinstance(event.get("args"), dict):
        return None
    return event


def _raw_paths(args: dict) -> list[str]:
    found: list[str] = []
    if isinstance(args.get("path"), str):
        found.append(args["path"])
    edits = args.get("edits")
    if isinstance(edits, list):
        found.extend(e["path"] for e in edits if isinstance(e, dict) and isinstance(e.get("path"), str))
    return found


def targets(event: dict) -> list[Target]:
    cwd = Path(event["cwd"]).resolve()
    seen: set[Path] = set()
    out: list[Target] = []
    folders = _agent_folders()
    for raw in _raw_paths(event["args"]):
        joined = Path(raw) if os.path.isabs(raw) else cwd / raw
        try:
            if joined.is_symlink():
                continue
            resolved = joined.resolve()
            rel = resolved.relative_to(cwd)
            if any(part.lower() in SKIP_SEGMENTS for part in rel.parts):
                continue
            if _protected_name(resolved.name) or any(f == resolved or f in resolved.parents for f in folders):
                continue
            info = resolved.lstat()
        except (OSError, ValueError, RuntimeError):
            continue
        if not stat.S_ISREG(info.st_mode) or info.st_nlink > 1 or info.st_size > MAX_FILE_BYTES or resolved in seen:
            continue
        seen.add(resolved)
        out.append(Target(resolved, rel.as_posix()))
    return out


def run(argv: list[str], cwd: str, timeout: float) -> tuple[int | None, str, str]:
    """Run without a shell in its own group. Returns (exit code, output, problem)."""
    try:
        proc = subprocess.Popen(
            argv,
            cwd=cwd,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
    except OSError as error:
        return None, "", f"could not start: {error.strerror or error}"
    try:
        out, _ = proc.communicate(timeout=timeout)
    except subprocess.TimeoutExpired:
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except OSError:
            proc.kill()
        try:
            proc.communicate(timeout=2)
        except subprocess.TimeoutExpired:
            for pipe in (proc.stdout, proc.stderr):
                if pipe:
                    pipe.close()
        return None, "", f"timed out after {timeout:g} s"
    return proc.returncode, out.decode("utf-8", "replace"), ""


def one_line(text: str, limit: int = 200) -> str:
    return " ".join(text.split())[:limit]


def timeout_from_env(name: str, default: float) -> float:
    try:
        value = float(os.environ.get(name, ""))
    except ValueError:
        return default
    return value if value > 0 else default
