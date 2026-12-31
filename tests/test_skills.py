"""Tests for skill discovery, frontmatter parsing, and the use_skill tool."""

from __future__ import annotations

from pathlib import Path

import pytest

from thcode.agent import Agent, build_system_prompt
from thcode.config import Config
from thcode.skills import SkillRegistry, parse_frontmatter
from thcode.tools import ToolExecutor, openai_tools


def make_skill(root: Path, dirname: str, body: str) -> Path:
    skill_dir = root / dirname
    skill_dir.mkdir(parents=True, exist_ok=True)
    path = skill_dir / "SKILL.md"
    path.write_text(body, encoding="utf-8")
    return path


SAMPLE = """---
name: commit-helper
description: 按 Conventional Commits 规范编写提交信息
---
# 提交流程

1. 运行 `git diff --staged` 查看改动。
2. 生成 `feat: ...` 格式的提交信息。
"""


# ------------------------------------------------------------- frontmatter
def test_parse_frontmatter_basic():
    meta, body = parse_frontmatter(SAMPLE)
    assert meta == {
        "name": "commit-helper",
        "description": "按 Conventional Commits 规范编写提交信息",
    }
    assert body.startswith("# 提交流程")
    assert "git diff --staged" in body


def test_parse_frontmatter_without_block_returns_whole_text():
    meta, body = parse_frontmatter("# just markdown\ncontent")
    assert meta == {}
    assert body == "# just markdown\ncontent"


def test_parse_frontmatter_quoted_and_folded_values():
    text = """---
name: "my-skill"
description: >
  line one
  line two
---
body
"""
    meta, body = parse_frontmatter(text)
    assert meta["name"] == "my-skill"
    assert meta["description"] == "line one line two"
    assert body == "body"


def test_parse_frontmatter_unclosed_is_not_frontmatter():
    text = "---\nname: x\nbody without closing"
    meta, body = parse_frontmatter(text)
    assert meta == {}
    assert body == text


# ---------------------------------------------------------------- discovery
def test_registry_loads_project_and_user_skills(tmp_path: Path):
    workspace = tmp_path / "ws"
    home = tmp_path / "home"
    make_skill(workspace / ".thcode" / "skills", "commit", SAMPLE)
    make_skill(home / ".thcode" / "skills", "release", "---\nname: release\ndescription: 发布流程\n---\nsteps")

    registry = SkillRegistry.default(workspace, home)
    assert set(registry.names()) == {"commit-helper", "release"}
    assert registry.get("commit-helper").source == "project"
    assert registry.get("release").source == "user"


def test_project_skill_overrides_user_skill(tmp_path: Path):
    workspace = tmp_path / "ws"
    home = tmp_path / "home"
    make_skill(workspace / ".thcode" / "skills", "x", "---\nname: dup\ndescription: project version\n---\nP")
    make_skill(home / ".thcode" / "skills", "x", "---\nname: dup\ndescription: user version\n---\nU")

    registry = SkillRegistry.default(workspace, home)
    skill = registry.get("dup")
    assert skill.source == "project"
    assert skill.body == "P"


def test_name_falls_back_to_directory_name(tmp_path: Path):
    workspace = tmp_path / "ws"
    make_skill(workspace / ".thcode" / "skills", "my-dir", "no frontmatter body")
    registry = SkillRegistry.default(workspace, tmp_path / "home")
    skill = registry.get("my-dir")
    assert skill is not None
    assert skill.description == ""
    assert skill.body == "no frontmatter body"


def test_get_is_case_insensitive_and_handles_missing(tmp_path: Path):
    workspace = tmp_path / "ws"
    make_skill(workspace / ".thcode" / "skills", "a", SAMPLE)
    registry = SkillRegistry.default(workspace, tmp_path / "home")
    assert registry.get("COMMIT-HELPER") is not None
    assert registry.get("nope") is None


def test_empty_registry_is_falsy(tmp_path: Path):
    registry = SkillRegistry.default(tmp_path / "ws", tmp_path / "home")
    assert not registry
    assert len(registry) == 0
    assert registry.catalog_text() == ""


# ---------------------------------------------------------------- use_skill
def test_use_skill_tool_returns_instructions(tmp_path: Path):
    workspace = tmp_path / "ws"
    workspace.mkdir()
    make_skill(workspace / ".thcode" / "skills", "commit", SAMPLE)
    registry = SkillRegistry.default(workspace, tmp_path / "home")
    ex = ToolExecutor(workspace, skills=registry)

    result = ex.execute("use_skill", {"name": "commit-helper"})
    assert result.ok
    assert "技能：commit-helper" in result.content
    assert "git diff --staged" in result.content
    assert "技能目录：" in result.content
    assert "commit-helper" in result.summary


def test_use_skill_unknown_returns_error_with_available(tmp_path: Path):
    workspace = tmp_path / "ws"
    workspace.mkdir()
    make_skill(workspace / ".thcode" / "skills", "commit", SAMPLE)
    registry = SkillRegistry.default(workspace, tmp_path / "home")
    ex = ToolExecutor(workspace, skills=registry)

    result = ex.execute("use_skill", {"name": "missing"})
    assert not result.ok
    assert "未找到技能" in result.content
    assert "commit-helper" in result.content


def test_use_skill_not_offered_when_no_skills(tmp_path: Path):
    ex = ToolExecutor(tmp_path)
    assert "use_skill" not in {t["function"]["name"] for t in openai_tools(include_use_skill=False)}
    result = ex.execute("use_skill", {"name": "x"})
    assert not result.ok
    assert "未知工具" in result.content


def test_use_skill_is_auto_approved(tmp_path: Path):
    workspace = tmp_path / "ws"
    workspace.mkdir()
    make_skill(workspace / ".thcode" / "skills", "commit", SAMPLE)
    registry = SkillRegistry.default(workspace, tmp_path / "home")

    def approve(name, preview):
        raise AssertionError("use_skill must not ask for approval")

    ex = ToolExecutor(workspace, approve_fn=approve, skills=registry)
    assert ex.execute("use_skill", {"name": "commit-helper"}).ok


def test_skill_supporting_files_readable_but_writes_still_blocked(tmp_path: Path):
    workspace = tmp_path / "ws"
    workspace.mkdir()
    home = tmp_path / "home"
    skill_dir = home / ".thcode" / "skills" / "demo"
    make_skill(home / ".thcode" / "skills", "demo", "---\nname: demo\ndescription: d\n---\nbody")
    (skill_dir / "notes.md").write_text("skill notes")
    registry = SkillRegistry.default(workspace, home)
    ex = ToolExecutor(workspace, auto_approve=True, skills=registry)

    read = ex.execute("read_file", {"path": str(skill_dir / "notes.md")})
    assert read.ok
    assert "skill notes" in read.content

    write = ex.execute("write_file", {"path": str(skill_dir / "evil.md"), "content": "x"})
    assert not write.ok
    assert not (skill_dir / "evil.md").exists()

    outside = ex.execute("read_file", {"path": str(tmp_path / "other.txt")})
    assert not outside.ok


# ------------------------------------------------------------ system prompt
def test_system_prompt_lists_skills_only_when_present(tmp_path: Path):
    workspace = tmp_path / "ws"
    make_skill(workspace / ".thcode" / "skills", "commit", SAMPLE)
    registry = SkillRegistry.default(workspace, tmp_path / "home")

    prompt = build_system_prompt(workspace, registry)
    assert "可用技能（skill）" in prompt
    assert "commit-helper" in prompt
    assert "use_skill" in prompt

    plain = build_system_prompt(workspace, None)
    assert "可用技能" not in plain
    assert "use_skill" not in plain


def test_agent_exposes_use_skill_and_injects_catalog(tmp_path: Path):
    workspace = tmp_path / "ws"
    workspace.mkdir()
    make_skill(workspace / ".thcode" / "skills", "commit", SAMPLE)
    registry = SkillRegistry.default(workspace, tmp_path / "home")

    class DummyClient:
        def __init__(self):
            self.calls = []

        def stream_chat(self, model, messages, tools=None, **kwargs):
            from thcode.client import StreamResult

            self.calls.append({"tools": tools, "messages": messages})
            return StreamResult(content="ok", tool_calls=[])

    class DummyUI:
        def __getattr__(self, name):
            return lambda *a, **k: None

    from thcode.sessions import SessionStore

    config = Config(api_key="k", proxy_token="p")
    client = DummyClient()
    agent = Agent(
        config=config,
        client=client,
        executor=ToolExecutor(workspace, skills=registry),
        ui=DummyUI(),
        session_store=SessionStore(tmp_path / "sessions"),
        autosave=False,
    )

    system = agent.messages[0]["content"]
    assert "commit-helper" in system
    agent.run_turn("hi")
    tool_names = {t["function"]["name"] for t in client.calls[0]["tools"]}
    assert "use_skill" in tool_names
