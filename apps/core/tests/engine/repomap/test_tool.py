"""The `repo_map` tool (AC11)."""

from __future__ import annotations

from pathlib import Path

import core.engine.repomap.map as repomap_map
import pytest
from core.engine.approval import Choice, Decision
from core.engine.guardrails.setup import Guardrails
from core.engine.guardrails.setup import prepare as prepare_guardrails
from core.engine.loop import Agent, Mode
from core.engine.provider.base import Done, TextDelta, ToolCall, ToolCallEvent
from core.engine.repomap.map import HEADER, RepoMap
from core.engine.tools.base import ToolContext, ToolResult
from core.engine.tools.text import TOOL_OUTPUT_LIMIT
from core.testing.fakes import MemoryRecorder, RecordingApprover, ScriptedProvider


@pytest.fixture
def ws(tmp_path: Path) -> Path:
    root = tmp_path / "work"
    (root / "pkg" / "sub").mkdir(parents=True)
    (root / "pkg" / "a.py").write_text("def alpha(x): ...\n")
    (root / "pkg" / "sub" / "b.ts").write_text("export function beta(y: number) {}\n")
    (root / "top.py").write_text("def gamma(): ...\n")
    (root / ".env").write_text("TOKEN=1\n")
    return root


@pytest.fixture
def approver() -> RecordingApprover:
    return RecordingApprover([Decision(Choice.ONCE)])


@pytest.fixture
def make_agent(approver: RecordingApprover):
    """`make_agent(ws, provider, built=True, guard=None, **options)` -> (agent, the map it was built with)."""

    def make(ws: Path, provider: ScriptedProvider, built: bool = True, guard: Guardrails | None = None, **options) -> tuple[Agent, RepoMap]:
        guard = guard or Guardrails.off(ws)
        rm = RepoMap(ws, guard)
        if built:
            rm.build(sorted(str(p.relative_to(ws)) for p in ws.rglob("*") if p.is_file() or p.is_symlink()))
        agent = Agent(provider, [], approver, ToolContext(ws, 5.0, guard=guard), 10, recorder=MemoryRecorder(), repomap=rm, **options)
        return agent, rm

    return make


def tool_of(agent: Agent):
    return next((t for t in agent.tools if t.name == "repo_map"), None)


async def call(agent: Agent, **args) -> ToolResult:
    tool = tool_of(agent)
    assert tool is not None
    result = await tool.prepare(args, agent.ctx)
    assert isinstance(result, ToolResult)
    return result


def provider() -> ScriptedProvider:
    return ScriptedProvider([[TextDelta("ok"), Done(1, 1)]], context_window=10_000)


async def test_folder_lists_every_file_below_with_outlines(ws: Path, make_agent) -> None:
    out = (await call(make_agent(ws, provider())[0], path="pkg")).output
    assert out.startswith(HEADER)
    assert "pkg/a.py:" in out and "def alpha(x)" in out and "pkg/sub/b.ts:" in out and "function beta(y: number)" in out
    assert "top.py" not in out
    default = (await call(make_agent(ws, provider())[0])).output
    assert "top.py:" in default and ".env" not in default


async def test_outside_missing_and_protected_paths_are_errors(ws: Path, make_agent) -> None:
    agent, _ = make_agent(ws, provider())
    for path in ("../x", "nope", ".env", "pkg/../.env", str(ws.parent)):
        result = await call(agent, path=path)
        assert result.is_error, path
    assert "TOKEN" not in (await call(agent, path=".env")).output


async def test_symlinks_out_of_the_workspace_or_to_protected_paths_are_refused(ws: Path, tmp_path: Path, make_agent) -> None:
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "o.py").write_text("def leaked(): ...\n")
    vault = ws / "vault"
    vault.mkdir()
    (vault / "v.py").write_text("def hidden(): ...\n")
    guard = prepare_guardrails(ws, None, {"guardrails": {"protected": ["vault/"]}}, {}, home=tmp_path / "home")
    (ws / "to_outside").symlink_to(outside)
    (ws / "to_env").symlink_to(ws / ".env")
    (ws / "to_vault").symlink_to(vault)
    agent, _ = make_agent(ws, provider(), guard=guard)
    for path in ("to_outside", "to_outside/o.py", "to_env", "to_vault", "to_vault/v.py", "vault", "vault/v.py"):
        result = await call(agent, path=path)
        assert result.is_error, path
        assert "leaked" not in result.output and "hidden" not in result.output and "TOKEN" not in result.output
    assert "hidden" not in (await call(agent)).output


async def test_an_absolute_path_inside_the_workspace_works(ws: Path, make_agent) -> None:
    out = (await call(make_agent(ws, provider())[0], path=str(ws / "pkg"))).output
    assert "pkg/a.py:" in out and "top.py" not in out


async def test_a_path_in_another_case_resolves_to_the_real_one(ws: Path, make_agent) -> None:
    if not (ws / "PKG").exists():
        pytest.skip("case-sensitive file system")
    out = (await call(make_agent(ws, provider())[0], path="PKG")).output
    assert "pkg/a.py:" in out


async def test_before_the_first_build_it_says_so(ws: Path, make_agent) -> None:
    result = await call(make_agent(ws, provider(), built=False)[0])
    assert result.is_error and result.output == "the repo map is still building"


async def test_output_is_cut_with_a_files_note(ws: Path, make_agent) -> None:
    for i in range(400):
        (ws / f"f{i:03}.py").write_text("\n".join(f"def function_number_{j}(a, b, c): ..." for j in range(20)))
    agent, _ = make_agent(ws, provider())
    out = (await call(agent)).output
    assert len(out) <= TOOL_OUTPUT_LIMIT and "more files" in out.splitlines()[-1]


async def test_a_big_folder_stops_building_blocks_at_the_limit(ws: Path, make_agent, monkeypatch: pytest.MonkeyPatch) -> None:
    for i in range(300):
        (ws / f"f{i:03}.py").write_text("\n".join(f"def function_number_{j}(a, b, c): ..." for j in range(20)))
    agent, rm = make_agent(ws, provider())
    found = rm.folder("")
    assert found is not None
    total = found[0]
    built: list[str] = []
    real = repomap_map._block
    monkeypatch.setattr(repomap_map, "_block", lambda rel, outline: built.append(rel) or real(rel, outline))
    result = await call(agent)
    assert total == 303
    shown = int(result.summary.split()[0])
    assert len(built) <= shown + 1 < 300
    assert result.output.splitlines()[-1] == f"…and {total - shown} more files"


async def test_works_in_plan_mode_without_a_dialog(ws: Path, make_agent, approver: RecordingApprover) -> None:
    p = ScriptedProvider([[ToolCallEvent(ToolCall("c1", "repo_map", {"path": "pkg"})), Done(1, 1)], [TextDelta("ok"), Done(1, 1)]], context_window=10_000)
    agent, _ = make_agent(ws, p)
    agent.set_mode(Mode.PLAN)
    await agent.run_turn("go", lambda e: None)
    assert "pkg/a.py:" in next(m.content for m in agent.history if m.role == "tool")
    assert approver.requests == []


async def test_offered_only_where_the_map_is(ws: Path, make_agent) -> None:
    assert tool_of(make_agent(ws, provider())[0]) is not None
    assert tool_of(make_agent(ws, provider(), repomap_share=0)[0]) is None
    assert tool_of(make_agent(ws, provider(), role="task")[0]) is None
    assert tool_of(make_agent(ws, provider(), subagent="x")[0]) is None


async def test_a_dot_folder_is_not_mistaken_for_the_root(ws: Path, make_agent) -> None:
    (ws / ".github").mkdir()
    (ws / ".github" / "x.py").write_text("def hook(): ...\n")
    agent, _ = make_agent(ws, provider())
    out = (await call(agent, path=".github")).output
    assert ".github/x.py:" in out and "top.py" not in out
