"""Tests for Ctrl-C / KeyboardInterrupt handling."""

from __future__ import annotations

import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

import pytest

from thcode.agent import Agent
from thcode.config import Config
from thcode.tools import ToolExecutor


def _make_agent(tmp_path: Path, client, ui=None):
    from thcode.sessions import SessionStore

    if ui is None:
        ui = DummyUI()
    return Agent(
        config=Config(api_key="k", proxy_token="p"),
        client=client,
        executor=ToolExecutor(tmp_path, auto_approve=True),
        ui=ui,
        session_store=SessionStore(tmp_path / "sessions"),
        autosave=False,
    )


class DummyUI:
    def __init__(self):
        self.warnings = []
        self.ended = 0

    def __getattr__(self, name):
        if name == "warn":
            return self.warnings.append
        if name == "end_stream":
            def _end():
                self.ended += 1
            return _end
        return lambda *a, **k: None


# ------------------------------------------------------------ history rollback
def test_keyboard_interrupt_during_stream_rolls_back_history(tmp_path: Path):
    class InterruptClient:
        def __init__(self):
            self.calls = []

        def stream_chat(self, model, messages, tools=None, on_text=None, **kw):
            self.calls.append(json.loads(json.dumps(messages)))
            raise KeyboardInterrupt()

    ui = DummyUI()
    client = InterruptClient()
    agent = _make_agent(tmp_path, client, ui)
    base_len = len(agent.messages)

    with pytest.raises(KeyboardInterrupt):
        agent.run_turn("do something")

    # The dangling user message is removed, leaving the history valid.
    assert len(agent.messages) == base_len
    assert agent.messages[-1]["role"] == "system"
    assert ui.ended >= 1  # stream was closed properly


def test_keyboard_interrupt_mid_tool_loop_rolls_back_all(tmp_path: Path):
    from thcode.client import StreamResult

    tool_call = {
        "id": "c1",
        "type": "function",
        "function": {"name": "read_file", "arguments": '{"path": "a.txt"}'},
    }

    class InterruptSecondCallClient:
        def __init__(self):
            self.n = 0

        def stream_chat(self, model, messages, tools=None, on_text=None, **kw):
            self.n += 1
            if self.n == 1:
                return StreamResult(content="", tool_calls=[tool_call])
            raise KeyboardInterrupt()

    (tmp_path / "a.txt").write_text("hello")
    agent = _make_agent(tmp_path, InterruptSecondCallClient(), DummyUI())
    base_len = len(agent.messages)

    with pytest.raises(KeyboardInterrupt):
        agent.run_turn("read then summarise")

    # user message, assistant tool_calls and tool result are all rolled back.
    assert len(agent.messages) == base_len
    assert agent.messages[-1]["role"] == "system"


def test_interrupt_in_approval_rolls_back_cleanly(tmp_path: Path):
    from thcode.client import StreamResult

    tool_call = {
        "id": "c1",
        "type": "function",
        "function": {"name": "write_file", "arguments": '{"path": "x.txt", "content": "y"}'},
    }

    class OneToolClient:
        def stream_chat(self, model, messages, tools=None, on_text=None, **kw):
            return StreamResult(content="", tool_calls=[tool_call])

    def approve(name, preview):
        raise KeyboardInterrupt()

    agent = Agent(
        config=Config(api_key="k", proxy_token="p"),
        client=OneToolClient(),
        executor=ToolExecutor(tmp_path, approve_fn=approve),
        ui=DummyUI(),
        autosave=False,
    )
    base_len = len(agent.messages)
    with pytest.raises(KeyboardInterrupt):
        agent.run_turn("write a file")
    assert len(agent.messages) == base_len
    assert not (tmp_path / "x.txt").exists()


# --------------------------------------------------------------- run_shell
def test_run_shell_interrupt_kills_child_and_returns_result(tmp_path: Path, monkeypatch):
    """Simulate Ctrl-C arriving while run_shell is waiting on a child process."""
    ex = ToolExecutor(tmp_path, auto_approve=True)
    child = subprocess.Popen(
        [sys.executable, "-c", "import time; time.sleep(30)"],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        start_new_session=True,
    )
    real_communicate = subprocess.Popen.communicate
    calls = {"n": 0}

    def fake_communicate(self, input=None, timeout=None):
        calls["n"] += 1
        if calls["n"] == 1:
            raise KeyboardInterrupt()
        return real_communicate(self, input=None, timeout=timeout)

    class FakePopen:
        def __init__(self, *a, **k):
            self._proc = child

        def __getattr__(self, item):
            return getattr(self._proc, item)

        def communicate(self, input=None, timeout=None):
            return fake_communicate(self._proc, input, timeout)

    monkeypatch.setattr(subprocess, "Popen", FakePopen)
    try:
        result = ex.execute("run_shell", {"cmd": "sleep 30"})
    finally:
        monkeypatch.undo()
        try:
            os.killpg(child.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        try:
            child.wait(timeout=5)
        except subprocess.TimeoutExpired:
            pass

    assert not result.ok
    assert "中断" in result.content
    assert "被用户中断" in result.summary
    assert calls["n"] >= 2  # first call interrupted, second collected output
    assert child.poll() is not None  # the child was actually killed


def test_run_shell_timeout_still_works(tmp_path: Path):
    ex = ToolExecutor(tmp_path, auto_approve=True)
    result = ex.execute("run_shell", {"cmd": "sleep 5", "timeout": 1})
    assert not result.ok
    assert "超时" in result.content


# --------------------------------------------------------------------- CLI
def test_exec_returns_130_on_keyboard_interrupt(tmp_path: Path, monkeypatch):
    from thcode import cli

    monkeypatch.setattr(cli, "_make_agent", lambda *a, **k: _RaisingAgent())
    code = cli.run_exec(Config(api_key="k", proxy_token="p"), tmp_path, cli.UI(plain=True), "task")
    assert code == 130


class _RaisingAgent:
    def __init__(self):
        self.messages = []

    def run_turn(self, *a, **k):
        raise KeyboardInterrupt()


def test_ui_end_stream_always_called(tmp_path: Path):
    class Client:
        def stream_chat(self, *a, **kw):
            raise KeyboardInterrupt()

    ui = DummyUI()
    agent = _make_agent(tmp_path, Client(), ui)
    with pytest.raises(KeyboardInterrupt):
        agent.run_turn("x")
    assert ui.ended == 1
