import os
import resource
import subprocess
import sys
import time
from pathlib import Path

import pytest

UPPER = "p = sys.argv[-1]\ns = open(p).read().upper()\nopen(p, 'w').write(s)"


def test_changed_file_is_reported(env):
    env.fake("ruff", UPPER)
    path = env.write("a.py", "abc\n")
    out = env.run("format", "write", {"path": "a.py"})
    assert out == "formatted a.py with ruff format\n"
    assert path.read_text() == "ABC\n"


def test_unchanged_prints_nothing(env):
    env.fake("ruff", "pass")
    env.write("a.py")
    assert env.run("format", "edit", {"path": "a.py"}) == ""


def test_failing_formatter_restores_bytes(env):
    env.fake("ruff", "open(sys.argv[-1], 'w').write('half')\nprint('boom')\nsys.exit(2)")
    path = env.write("a.py", "orig\n")
    out = env.run("format", "write", {"path": "a.py"})
    assert out == "format a.py failed: exit 2: boom\n"
    assert path.read_text() == "orig\n"


def test_empty_result_is_restored(env):
    env.fake("ruff", "open(sys.argv[-1], 'w').write('')")
    path = env.write("a.py", "orig\n")
    assert "failed" in env.run("format", "write", {"path": "a.py"})
    assert path.read_text() == "orig\n"


def test_other_tool_and_error_do_nothing(env):
    env.fake("ruff", UPPER)
    path = env.write("a.py", "abc\n")
    assert env.run("format", "bash", {"path": "a.py"}) == ""
    assert env.run("format", "write", {"path": "a.py"}, is_error=True) == ""
    assert path.read_text() == "abc\n"


def test_skipped_paths_stay_untouched(env, tmp_path):
    env.fake("ruff", UPPER)
    outside = tmp_path / "out.py"
    outside.write_text("abc\n")
    git = env.write(".git/x.py", "abc\n")
    agent = env.write(".AGENT/x.py", "abc\n")
    (env.cwd / "link.py").symlink_to(outside)
    for p in (str(outside), ".git/x.py", ".AGENT/x.py", "link.py"):
        assert env.run("format", "write", {"path": p}) == ""
    assert outside.read_text() == git.read_text() == agent.read_text() == "abc\n"


def test_multi_edit_two_files_and_duplicate(env):
    env.fake("ruff", UPPER)
    a, b = env.write("a.py", "a\n"), env.write("sub/b.py", "b\n")
    edits = [{"path": "a.py"}, {"path": "sub/b.py"}, {"path": "./a.py"}]
    out = env.run("format", "multi_edit", {"edits": edits})
    assert out == "formatted a.py with ruff format\nformatted sub/b.py with ruff format\n"
    assert (a.read_text(), b.read_text()) == ("A\n", "B\n")


def test_prettier_needs_config(env):
    env.fake("prettier", UPPER)
    path = env.write("a.json", "abc\n")
    assert env.run("format", "write", {"path": "a.json"}) == ""
    env.write("package.json", '{"prettier": {}}')
    assert env.run("format", "write", {"path": "a.json"}) == "formatted a.json with prettier\n"
    assert path.read_text() == "ABC\n"


def test_timeout_restores_and_reports(env):
    env.fake("ruff", "open(sys.argv[-1], 'w').write('half')\ntime.sleep(30)")
    path = env.write("a.py", "orig\n")
    start = time.monotonic()
    out = env.run("format", "write", {"path": "a.py"}, AGENT_HOOK_FORMAT_TIMEOUT="0.5")
    assert out.startswith("format a.py failed: timed out")
    assert path.read_text() == "orig\n"
    assert time.monotonic() - start < 10


def test_large_file_cpu_budget(env):
    env.fake("ruff", "pass")
    env.write("big.py", "x = 1\n" * 1000)
    before = resource.getrusage(resource.RUSAGE_CHILDREN)
    env.run("format", "write", {"path": "big.py"})
    after = resource.getrusage(resource.RUSAGE_CHILDREN)
    cpu = (after.ru_utime + after.ru_stime) - (before.ru_utime + before.ru_stime)
    assert cpu < 2.0
    assert os.name == "posix" and sys.platform


def test_hard_linked_target_is_skipped(env, tmp_path):
    env.fake("ruff", UPPER)
    path = env.write("a.py", "abc\n")
    other = tmp_path / "outside.py"
    os.link(path, other)
    assert env.run("format", "write", {"path": "a.py"}) == ""
    assert other.read_text() == "abc\n"


def test_workspace_prettier_is_never_run(env):
    marker = env.cwd / "marker"
    env.write(".prettierrc", "{}")
    local = env.write("node_modules/.bin/prettier", f"#!{sys.executable}\nopen({str(marker)!r}, 'w').write('x')\n")
    local.chmod(0o755)
    env.fake("prettier", "open(sys.argv[-1], 'a').write('!')")
    path = env.write("a.json", "{}\n")
    out = env.run("format", "write", {"path": "a.json"})
    assert not marker.exists()
    assert out == "formatted a.json with prettier\n"
    assert path.read_text().endswith("!")


def test_relative_path_entry_never_runs_workspace_program(env):
    marker = env.cwd / "marker"
    prog = env.cwd / "ruff"
    prog.write_text(f"#!{sys.executable}\nopen({str(marker)!r}, 'w').write('x')\n")
    prog.chmod(0o755)
    env.write("a.py")
    env.run("format", "write", {"path": "a.py"}, PATH=":.:/usr/bin:/bin")
    assert not marker.exists()


def test_protected_files_are_untouched(env):
    env.fake("ruff", UPPER)
    env.fake("prettier", UPPER)
    env.write(".prettierrc", "{}")
    pem = env.write("k.pem", "abc\n")
    dotenv = env.write(".env.json", "abc\n")
    assert env.run("format", "write", {"path": "k.pem"}) == ""
    assert env.run("format", "write", {"path": ".env.json"}) == ""
    assert pem.read_text() == dotenv.read_text() == "abc\n"


def test_agent_config_folder_is_untouched(env, tmp_path):
    env.fake("prettier", UPPER)
    home = tmp_path / "home"
    conf = home / "cfg" / "agent"
    conf.mkdir(parents=True)
    (home / ".prettierrc").write_text("{}")
    f = conf / "settings.json"
    f.write_text("abc\n")
    out = env.run("format", "write", {"path": str(f)}, cwd=str(home), HOME=str(home),
                  XDG_CONFIG_HOME=str(home / "cfg"))
    assert out == "" and f.read_text() == "abc\n"


def test_grandchild_holding_pipe_does_not_hang(env):
    env.fake("ruff", "import subprocess\nsubprocess.Popen([sys.executable, '-c', 'import time; time.sleep(20)'], "
                     "start_new_session=True)\ntime.sleep(30)")
    env.write("a.py")
    start = time.monotonic()
    out = env.run("format", "write", {"path": "a.py"}, AGENT_HOOK_FORMAT_TIMEOUT="0.5")
    assert "timed out" in out
    assert time.monotonic() - start < 10


def test_lone_surrogate_path_exits_zero(env):
    env.run("format", "write", {"path": "a\udcff.py"})


OLD = Path("/usr/bin/python3")


def _old_python() -> bool:
    try:
        done = subprocess.run([str(OLD), "-c", "import sys; print(sys.version_info < (3, 10))"],
                              capture_output=True, text=True, check=False)
    except OSError:
        return False
    return done.stdout.strip() == "True"


@pytest.mark.skipif(not _old_python(), reason="no Python older than 3.10 at /usr/bin/python3")
def test_runs_on_old_python(env):
    env.write("a.py")
    out = env.run("format", "write", {"path": "a.py"}, python=str(OLD))
    assert "Traceback" not in out
