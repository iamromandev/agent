"""`read_env`: the process environment first, then `<root>/.env`."""

from __future__ import annotations

import os
import threading
from pathlib import Path

from sdk.envfile import read_env
from sdk.guardrails.setup import Guardrails
from sdk.plugins import PluginCommand, PluginContext


def _env(tmp_path: Path, text: str) -> None:
    (tmp_path / ".env").write_text(text)


def test_environment_wins_over_dotenv(tmp_path: Path) -> None:
    _env(tmp_path, "A=file\nB=file\n")
    assert read_env(tmp_path, ["A", "B"], {"A": "env"}) == {"A": "env", "B": "file"}


def test_dotenv_format(tmp_path: Path) -> None:
    _env(tmp_path, "# c\n\nexport A=\"x y\"\nB='q'\nC=plain # note\nD=\"keep # this\"\nnot a line\n")
    assert read_env(tmp_path, ["A", "B", "C", "D"], {}) == {"A": "x y", "B": "q", "C": "plain", "D": "keep # this"}


def test_blank_value_and_unasked_names_are_left_out(tmp_path: Path) -> None:
    _env(tmp_path, "A=  \nB=1\nC=2\n")
    assert read_env(tmp_path, ["A", "B"], {"A": " "}) == {"B": "1"}


def test_missing_oversize_or_binary_file_is_ignored(tmp_path: Path) -> None:
    assert read_env(tmp_path, ["A"], {}) == {}
    _env(tmp_path, "A=1\n" + "#" * 70_000)
    assert read_env(tmp_path, ["A"], {}) == {}
    (tmp_path / ".env").write_bytes(b"A=\xff\xfe\n")
    assert read_env(tmp_path, ["A"], {}) == {}


def test_fifo_dotenv_is_ignored_and_does_not_block(tmp_path: Path) -> None:
    os.mkfifo(tmp_path / ".env")
    out: list[dict[str, str]] = []
    t = threading.Thread(target=lambda: out.append(read_env(tmp_path, ["A"], {})), daemon=True)
    t.start()
    t.join(3)
    assert not t.is_alive(), "read_env blocked on a FIFO"
    assert out == [{}]


def test_dotenv_symlink_is_followed(tmp_path: Path) -> None:
    (tmp_path / "real").write_text("A=1\n")
    (tmp_path / ".env").symlink_to(tmp_path / "real")
    assert read_env(tmp_path, ["A"], {}) == {"A": "1"}


def test_bom_quoted_comment_and_bad_keys(tmp_path: Path) -> None:
    (tmp_path / ".env").write_bytes(b'\xef\xbb\xbfA=1\nB="x" # c\nC="open\nD=\'y\'z\n1X=bad\nE F=bad\n')
    assert read_env(tmp_path, ["A", "B", "C", "D", "1X", "E F"], {}) == {"A": "1", "B": "x", "C": '"open', "D": "y"}


def test_plugin_types_defaults() -> None:
    async def run(text: str, host: object) -> None: ...

    assert PluginCommand("hello", "says hi", run).name == "hello"
    ctx = PluginContext(None, Guardrails.off(Path(".")), Path("."))
    ctx.warn("ignored")  # the default warn is a no-op
