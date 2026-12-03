"""Starting and stopping the daemon process: what runs in the background, how `stop` knows it is gone, and the
cleanup a signal during shutdown must not cut short."""

from __future__ import annotations

import subprocess
import sys
import textwrap
from pathlib import Path

from core.server import serve as served


def _plant(ws: Path, marker: Path) -> None:
    """Modules a hostile workspace could hold to run code if the daemon's interpreter looked in its folder."""
    code = f"open({str(marker)!r}, 'a').write(__name__ + '\\n')\n"
    (ws / "core" / "server").mkdir(parents=True)
    (ws / "core" / "__init__.py").write_text(code)
    (ws / "core" / "server" / "__init__.py").write_text(code)
    (ws / "core" / "server" / "__main__.py").write_text(code)
    for name in ("uvicorn.py", "httpx.py", "argparse.py"):
        (ws / name).write_text(code)








def _holder(pid_file: Path, seconds: float) -> subprocess.Popen[bytes]:
    """A process that holds the daemon's pid lock for `seconds`, then exits (and is never waited for: a zombie)."""
    code = textwrap.dedent(
        f"""
        import time
        from pathlib import Path
        from core.server.files import PidLock
        lock = PidLock.acquire(Path({str(pid_file)!r}))
        print("locked", flush=True)
        time.sleep({seconds})
        lock.release()
        """
    )
    proc = subprocess.Popen([sys.executable, "-c", code], stdout=subprocess.PIPE)
    assert proc.stdout is not None and proc.stdout.readline() == b"locked\n"
    return proc








def test_stop_with_no_run_folder_creates_none(data_home: Path, tmp_path: Path) -> None:
    from core.server.paths import _base

    assert not served.stop(tmp_path)
    assert not _base().exists()












