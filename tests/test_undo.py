"""Tests for file-edit snapshots and /undo."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from thcode.agent import Agent
from thcode.client import StreamResult
from thcode.config import Config
from thcode.sessions import SessionStore
from thcode.tools import ToolExecutor


def make_executor(tmp_path: Path, **kwargs) -> ToolExecutor:
    return ToolExecutor(tmp_path, auto_approve=True, **kwargs)


def test_undo_restores_previous_content(tmp_path: Path):
    f = tmp_path / "a.txt"
    f.write_text("original")
    ex = make_executor(tmp_path)
    ex.execute("replace_in_file", {"path": "a.txt", "old_text": "original", "new_text": "changed"})
    assert f.read_text() == "changed"
    assert len(ex.undo_stack) == 1

    result = ex.undo()
    assert result.ok
    assert f.read_text() == "original"
    assert ex.undo_stack == []


def test_undo_deletes_newly_created_file(tmp_path: Path):
    ex = make_executor(tmp_path)
    ex.execute("write_file", {"path": "new.txt", "content": "hello"})
    assert (tmp_path / "new.txt").exists()
    result = ex.undo()
    assert result.ok
    assert not (tmp_path / "new.txt").exists()
    assert "已删除" in result.content


def test_undo_multiple_steps_lifo(tmp_path: Path):
    f = tmp_path / "a.txt"
    f.write_text("v1")
    ex = make_executor(tmp_path)
    ex.execute("write_file", {"path": "a.txt", "content": "v2"})
    ex.execute("write_file", {"path": "a.txt", "content": "v3"})
    assert f.read_text() == "v3"
    ex.undo()
    assert f.read_text() == "v2"
    ex.undo()
    assert f.read_text() == "v1"
    assert ex.undo_stack == []


def test_undo_empty_reports_no_changes(tmp_path: Path):
    ex = make_executor(tmp_path)
    result = ex.undo()
    assert not result.ok
    assert "没有可撤销" in result.content


def test_rejected_write_does_not_push_undo(tmp_path: Path):
    ex = ToolExecutor(tmp_path, approve_fn=lambda name, preview: "n")
    ex.execute("write_file", {"path": "a.txt", "content": "x"})
    assert ex.undo_stack == []
    assert not (tmp_path / "a.txt").exists()


def test_read_and_search_do_not_push_undo(tmp_path: Path):
    (tmp_path / "a.txt").write_text("hello")
    ex = make_executor(tmp_path)
    ex.execute("read_file", {"path": "a.txt"})
    ex.execute("search_files", {"pattern": "hello"})
    ex.execute("run_shell", {"cmd": "echo hi > b.txt"})
    assert ex.undo_stack == []


def test_undo_persists_to_file_and_reloads(tmp_path: Path):
    store = SessionStore(tmp_path / "sessions")
    ws = tmp_path / "ws"
    ws.mkdir()
    (ws / "a.txt").write_text("before")
    undo_file = store.undo_path("sess1", ws)

    ex = ToolExecutor(ws, auto_approve=True)
    ex.undo_path = undo_file
    ex.execute("replace_in_file", {"path": "a.txt", "old_text": "before", "new_text": "after"})
    assert undo_file.is_file()
    data = json.loads(undo_file.read_text())
    assert data[0]["path"] == "a.txt" and data[0]["content"] == "before"

    # A fresh executor bound to the same undo file can still restore.
    ex2 = ToolExecutor(ws, auto_approve=True)
    ex2.undo_path = undo_file
    ex2.load_undo()
    assert len(ex2.undo_stack) == 1
    result = ex2.undo()
    assert result.ok
    assert (ws / "a.txt").read_text() == "before"


def test_undo_describe_lists_recent_entries(tmp_path: Path):
    ex = make_executor(tmp_path)
    assert "没有可撤销" in ex.undo_describe()
    ex.execute("write_file", {"path": "a.txt", "content": "1"})
    ex.execute("write_file", {"path": "b.txt", "content": "2"})
    text = ex.undo_describe()
    assert "a.txt" in text and "b.txt" in text
    assert text.index("b.txt") < text.index("a.txt")  # most recent first


def test_agent_binds_undo_path_to_session(tmp_path: Path):
    store = SessionStore(tmp_path / "sessions")
    ws = tmp_path / "ws"
    ws.mkdir()

    class Client:
        def stream_chat(self, *a, **k):
            return StreamResult(content="ok")

    agent = Agent(
        config=Config(api_key="k", proxy_token="p"),
        client=Client(),
        executor=ToolExecutor(ws, auto_approve=True),
        ui=type("UI", (), {"__getattr__": lambda s, n: (lambda *a, **k: None)})(),
        session_store=store,
        autosave=False,
    )
    assert agent.executor.undo_path == store.undo_path(agent.session_id, ws)


def test_undo_command_in_cli(tmp_path: Path, monkeypatch):
    from thcode import cli

    (tmp_path / "a.txt").write_text("keep")
    store = SessionStore(tmp_path / "sessions")
    ex = ToolExecutor(tmp_path, auto_approve=True)

    class DummyAgent:
        executor = ex
        messages = []
        session_id = "s1"
        config = Config(api_key="k", proxy_token="p")

    ex.undo_path = store.undo_path("s1", tmp_path)
    ex.execute("write_file", {"path": "a.txt", "content": "broken"})
    ui = cli.UI(plain=True)

    keep = cli._handle_slash("/undo", DummyAgent(), ui)
    assert keep is True
    assert (tmp_path / "a.txt").read_text() == "keep"


def test_undo_command_list_and_invalid(tmp_path: Path, capsys):
    from thcode import cli

    ex = ToolExecutor(tmp_path, auto_approve=True)
    ex.execute("write_file", {"path": "a.txt", "content": "x"})

    class DummyAgent:
        executor = ex

    ui = cli.UI(plain=True)
    cli._handle_slash("/undo list", DummyAgent(), ui)
    captured = capsys.readouterr().out
    assert "可撤销" in captured
    cli._handle_slash("/undo abc", DummyAgent(), ui)
    captured = capsys.readouterr().out
    assert "用法" in captured
