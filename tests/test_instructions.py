"""Tests for AGENTS.md / CLAUDE.md project instruction loading."""

from __future__ import annotations

from pathlib import Path

from thcode.agent import Agent, build_system_prompt
from thcode.client import StreamResult
from thcode.config import Config
from thcode.instructions import (
    find_repo_root,
    load_instructions,
    render_instructions,
)
from thcode.tools import ToolExecutor


def write(path: Path, content: str) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8")
    return path


def test_loads_agents_md_from_workspace(tmp_path: Path):
    write(tmp_path / "AGENTS.md", "# 项目约定\n\n- 使用 pytest 运行测试\n")
    files = load_instructions(tmp_path)
    assert len(files) == 1
    assert files[0].path == (tmp_path / "AGENTS.md").resolve()
    assert "使用 pytest 运行测试" in files[0].text
    assert files[0].truncated is False


def test_missing_instructions_yields_empty(tmp_path: Path):
    assert load_instructions(tmp_path) == []
    assert render_instructions([], tmp_path) == ""


def test_loads_from_repo_root_when_workspace_is_subdir(tmp_path: Path):
    (tmp_path / ".git").mkdir()
    write(tmp_path / "AGENTS.md", "repo root rules")
    sub = tmp_path / "packages" / "app"
    sub.mkdir(parents=True)
    files = load_instructions(sub)
    paths = [f.path for f in files]
    assert (tmp_path / "AGENTS.md").resolve() in paths


def test_root_and_workspace_both_loaded_top_down(tmp_path: Path):
    (tmp_path / ".git").mkdir()
    write(tmp_path / "AGENTS.md", "root rules")
    sub = tmp_path / "sub"
    sub.mkdir()
    write(sub / "AGENTS.md", "sub rules")
    files = load_instructions(sub)
    texts = [f.text for f in files]
    assert texts == ["root rules", "sub rules"]


def test_claude_md_used_as_fallback(tmp_path: Path):
    write(tmp_path / "CLAUDE.md", "claude rules")
    files = load_instructions(tmp_path)
    assert len(files) == 1
    assert files[0].text == "claude rules"


def test_agents_md_preferred_over_claude_md(tmp_path: Path):
    write(tmp_path / "AGENTS.md", "agents rules")
    write(tmp_path / "CLAUDE.md", "claude rules")
    files = load_instructions(tmp_path)
    assert [f.text for f in files] == ["agents rules"]


def test_large_instructions_are_truncated(tmp_path: Path):
    write(tmp_path / "AGENTS.md", "x" * 5000)
    files = load_instructions(tmp_path, max_chars=100, max_bytes=10_000)
    assert files[0].truncated is True
    assert len(files[0].text) < 200
    assert "已截断" in files[0].text


def test_byte_limit_truncates_before_decode(tmp_path: Path):
    write(tmp_path / "AGENTS.md", "abc" * 1000)
    files = load_instructions(tmp_path, max_bytes=100, max_chars=10_000)
    assert files[0].truncated is True
    assert len(files[0].text) == 100


def test_symlink_escaping_outside_is_ignored(tmp_path: Path):
    outside = write(tmp_path / "outside.md", "secret")
    ws = tmp_path / "ws"
    ws.mkdir()
    (ws / "AGENTS.md").symlink_to(outside)
    files = load_instructions(ws)
    assert files == []


def test_find_repo_root_walks_up_to_git(tmp_path: Path):
    (tmp_path / ".git").mkdir()
    deep = tmp_path / "a" / "b"
    deep.mkdir(parents=True)
    assert find_repo_root(deep) == tmp_path.resolve()


def test_find_repo_root_without_marker_is_workspace(tmp_path: Path):
    assert find_repo_root(tmp_path) == tmp_path.resolve()


def test_render_instructions_section(tmp_path: Path):
    write(tmp_path / "AGENTS.md", "- build: make")
    files = load_instructions(tmp_path)
    rendered = render_instructions(files, tmp_path)
    assert "项目说明" in rendered
    assert "AGENTS.md" in rendered
    assert "- build: make" in rendered


def test_build_system_prompt_includes_instructions_only_when_present(tmp_path: Path):
    prompt_without = build_system_prompt(tmp_path, None, [])
    assert "项目说明" not in prompt_without
    assert "AGENTS.md" not in prompt_without

    write(tmp_path / "AGENTS.md", "禁止修改 vendor/ 目录")
    files = load_instructions(tmp_path)
    prompt_with = build_system_prompt(tmp_path, None, files)
    assert "项目说明" in prompt_with
    assert "禁止修改 vendor/ 目录" in prompt_with


def test_agent_system_message_contains_agents_md(tmp_path: Path):
    ws = tmp_path / "ws"
    ws.mkdir()
    write(ws / "AGENTS.md", "项目规范：所有函数必须有类型注解")

    class DummyClient:
        def __init__(self):
            self.calls = []

        def stream_chat(self, model, messages, tools=None, **kw):
            self.calls.append(messages)
            return StreamResult(content="ok", tool_calls=[])

    class DummyUI:
        def __getattr__(self, name):
            return lambda *a, **k: None

    agent = Agent(
        config=Config(api_key="k", proxy_token="p"),
        client=DummyClient(),
        executor=ToolExecutor(ws, auto_approve=True),
        ui=DummyUI(),
        autosave=False,
    )
    system = agent.messages[0]["content"]
    assert "项目规范：所有函数必须有类型注解" in system
    assert "AGENTS.md" in system


def test_reset_rereads_agents_md(tmp_path: Path):
    ws = tmp_path / "ws"
    ws.mkdir()
    write(ws / "AGENTS.md", "version one")

    class DummyClient:
        def stream_chat(self, *a, **k):
            return StreamResult(content="ok")

    class DummyUI:
        def __getattr__(self, name):
            return lambda *a, **k: None

    agent = Agent(
        config=Config(api_key="k", proxy_token="p"),
        client=DummyClient(),
        executor=ToolExecutor(ws, auto_approve=True),
        ui=DummyUI(),
        autosave=False,
    )
    assert "version one" in agent.messages[0]["content"]
    write(ws / "AGENTS.md", "version two")
    agent.reset()
    assert "version two" in agent.messages[0]["content"]
