"""Tests for workspace path boundary, tools, and approval flow."""

from __future__ import annotations

import json
import os
import shutil
from pathlib import Path

import pytest

from thcode.security import PathEscapeError, resolve_in_workspace
from thcode.tools import ToolExecutor, truncate_head_tail


def make_executor(tmp_path: Path, **kwargs) -> ToolExecutor:
    return ToolExecutor(tmp_path, **kwargs)


# ----------------------------------------------------------------- boundary
def test_resolve_allows_relative_and_nested(tmp_path: Path):
    assert resolve_in_workspace("a.txt", tmp_path) == (tmp_path / "a.txt").resolve()
    assert resolve_in_workspace("sub/../b.txt", tmp_path) == (tmp_path / "b.txt").resolve()


@pytest.mark.parametrize("evil", ["../outside.txt", "/etc/passwd", "sub/../../outside.txt"])
def test_resolve_rejects_escape(tmp_path: Path, evil: str):
    (tmp_path / "sub").mkdir()
    with pytest.raises(PathEscapeError):
        resolve_in_workspace(evil, tmp_path)


def test_resolve_rejects_symlink_escape(tmp_path: Path):
    workspace = tmp_path / "ws"
    workspace.mkdir()
    outside = tmp_path / "secret.txt"
    outside.write_text("secret")
    (workspace / "link.txt").symlink_to(outside)
    with pytest.raises(PathEscapeError):
        resolve_in_workspace("link.txt", workspace)


def test_executor_blocks_read_outside_workspace(tmp_path: Path):
    workspace = tmp_path / "ws"
    workspace.mkdir()
    (tmp_path / "secret.txt").write_text("top secret")
    ex = make_executor(workspace)
    result = ex.execute("read_file", {"path": "../secret.txt"})
    assert not result.ok
    assert "越界" in result.content
    assert "top secret" not in result.content


def test_executor_blocks_write_outside_workspace(tmp_path: Path):
    workspace = tmp_path / "ws"
    workspace.mkdir()
    ex = make_executor(workspace, auto_approve=True)
    result = ex.execute("write_file", {"path": "../evil.txt", "content": "x"})
    assert not result.ok
    assert not (tmp_path / "evil.txt").exists()


# ----------------------------------------------------------------- read_file
def test_read_file_with_line_numbers_and_range(tmp_path: Path):
    (tmp_path / "a.txt").write_text("\n".join(f"line{i}" for i in range(1, 11)))
    ex = make_executor(tmp_path)
    result = ex.execute("read_file", {"path": "a.txt", "start_line": 3, "end_line": 5})
    assert result.ok
    assert "     3\tline3" in result.content
    assert "     5\tline5" in result.content
    assert "line2" not in result.content
    assert "line6" not in result.content


def test_read_file_respects_max_lines(tmp_path: Path):
    (tmp_path / "big.txt").write_text("\n".join(str(i) for i in range(100)))
    ex = make_executor(tmp_path, max_read_lines=10)
    result = ex.execute("read_file", {"path": "big.txt"})
    assert result.ok
    assert "已截断" in result.content
    assert result.content.count("\n") <= 12


# -------------------------------------------------------------- write/replace
def test_write_file_requires_approval_and_shows_diff(tmp_path: Path):
    previews = []

    def approve(name: str, preview: str) -> str:
        previews.append(preview)
        return "n"

    ex = make_executor(tmp_path, approve_fn=approve)
    result = ex.execute("write_file", {"path": "new.txt", "content": "hello\n"})
    assert not result.ok
    assert "拒绝" in result.content
    assert not (tmp_path / "new.txt").exists()
    assert previews and "+hello" in previews[0]


def test_write_file_auto_approve_session(tmp_path: Path):
    decisions = ["a", "n"]

    def approve(name: str, preview: str) -> str:
        return decisions.pop(0)

    ex = make_executor(tmp_path, approve_fn=approve)
    first = ex.execute("write_file", {"path": "a.txt", "content": "one"})
    assert first.ok
    assert (tmp_path / "a.txt").read_text() == "one"
    # session approval means the second write does not prompt again
    second = ex.execute("write_file", {"path": "b.txt", "content": "two"})
    assert second.ok
    assert (tmp_path / "b.txt").read_text() == "two"
    assert "write_file" in ex.session_approved


def test_write_file_global_auto_approve_skips_prompt(tmp_path: Path):
    def approve(name: str, preview: str) -> str:
        raise AssertionError("should not prompt")

    ex = make_executor(tmp_path, auto_approve=True, approve_fn=approve)
    result = ex.execute("write_file", {"path": "sub/dir/x.txt", "content": "data"})
    assert result.ok
    assert (tmp_path / "sub" / "dir" / "x.txt").read_text() == "data"


def test_replace_in_file_errors_when_not_found_or_ambiguous(tmp_path: Path):
    (tmp_path / "f.txt").write_text("alpha beta alpha")
    ex = make_executor(tmp_path, auto_approve=True)
    missing = ex.execute("replace_in_file", {"path": "f.txt", "old_text": "gamma", "new_text": "x"})
    assert not missing.ok
    assert "未找到" in missing.content
    ambiguous = ex.execute("replace_in_file", {"path": "f.txt", "old_text": "alpha", "new_text": "x"})
    assert not ambiguous.ok
    assert "2 处" in ambiguous.content
    assert (tmp_path / "f.txt").read_text() == "alpha beta alpha"


def test_replace_in_file_success_and_diff_preview(tmp_path: Path):
    (tmp_path / "f.txt").write_text("alpha\nbeta\ngamma\n")
    previews = []

    def approve(name, preview):
        previews.append(preview)
        return "y"

    ex = make_executor(tmp_path, approve_fn=approve)
    result = ex.execute(
        "replace_in_file", {"path": "f.txt", "old_text": "beta", "new_text": "BETA"}
    )
    assert result.ok
    assert (tmp_path / "f.txt").read_text() == "alpha\nBETA\ngamma\n"
    assert "-beta" in previews[0] and "+BETA" in previews[0]


def test_replace_in_file_blocks_escape(tmp_path: Path):
    ws = tmp_path / "ws"
    ws.mkdir()
    (tmp_path / "o.txt").write_text("a")
    ex = make_executor(ws, auto_approve=True)
    result = ex.execute("replace_in_file", {"path": "../o.txt", "old_text": "a", "new_text": "b"})
    assert not result.ok
    assert (tmp_path / "o.txt").read_text() == "a"


# --------------------------------------------------------------- search_files
def test_search_files_python_fallback_and_ignores_dirs(tmp_path: Path, monkeypatch):
    monkeypatch.setattr(shutil, "which", lambda _: None)
    (tmp_path / "src").mkdir()
    (tmp_path / "src" / "app.py").write_text("def needle():\n    pass\n")
    for ignored in (".git", "node_modules", "__pycache__"):
        d = tmp_path / ignored
        d.mkdir()
        (d / "x.py").write_text("needle hidden\n")
    ex = make_executor(tmp_path)
    result = ex.execute("search_files", {"pattern": "needle"})
    assert result.ok
    assert "src/app.py:1" in result.content
    assert "node_modules" not in result.content
    assert ".git" not in result.content
    assert "__pycache__" not in result.content


def test_search_files_rejects_escape(tmp_path: Path):
    ex = make_executor(tmp_path / "ws")
    (tmp_path / "ws").mkdir(exist_ok=True)
    result = ex.execute("search_files", {"pattern": "x", "path": ".."})
    assert not result.ok
    assert "越界" in result.content


def test_search_files_invalid_regex_falls_back_to_literal(tmp_path: Path, monkeypatch):
    monkeypatch.setattr(shutil, "which", lambda _: None)
    (tmp_path / "a.txt").write_text("value = arr[0]\n")
    ex = make_executor(tmp_path)
    result = ex.execute("search_files", {"pattern": "arr[0"})
    assert result.ok
    assert "a.txt:1" in result.content


# ------------------------------------------------------------------ run_shell
def test_run_shell_captures_output_and_exit_code(tmp_path: Path):
    ex = make_executor(tmp_path, auto_approve=True)
    result = ex.execute("run_shell", {"cmd": "echo hi && echo err >&2 && exit 3"})
    assert not result.ok
    assert "exit_code: 3" in result.content
    assert "hi" in result.content
    assert "err" in result.content


def test_run_shell_requires_approval(tmp_path: Path):
    ex = make_executor(tmp_path, approve_fn=lambda n, p: "n")
    result = ex.execute("run_shell", {"cmd": "echo nope"})
    assert not result.ok
    assert "拒绝" in result.content
    assert "nope" not in result.content


def test_run_shell_timeout(tmp_path: Path):
    ex = make_executor(tmp_path, auto_approve=True)
    result = ex.execute("run_shell", {"cmd": "sleep 5", "timeout": 1})
    assert not result.ok
    assert "超时" in result.content


def test_truncate_head_tail_keeps_both_ends():
    text = "START" + "x" * 5000 + "END"
    out = truncate_head_tail(text, 200)
    assert out.startswith("START")
    assert out.endswith("END")
    assert "省略" in out
    assert len(out) < 400


def test_unknown_tool_returns_error(tmp_path: Path):
    ex = make_executor(tmp_path)
    result = ex.execute("rm_rf", {})
    assert not result.ok
    assert "未知工具" in result.content


def test_tools_schema_is_openai_format():
    from thcode.tools import openai_tools

    specs = openai_tools()
    names = {s["function"]["name"] for s in specs}
    assert names == {
        "read_file",
        "write_file",
        "replace_in_file",
        "search_files",
        "run_shell",
        "view_image",
    }
    for spec in specs:
        assert spec["type"] == "function"
        assert spec["function"]["parameters"]["type"] == "object"
