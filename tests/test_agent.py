"""Tests for arguments tolerance, the tool-calling loop, and max-round guard."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from thcode.agent import Agent, parse_tool_arguments
from thcode.client import StreamResult
from thcode.config import Config
from thcode.tools import ToolExecutor


class FakeUI:
    def __init__(self) -> None:
        self.warnings: list[str] = []
        self.tool_calls: list[tuple[str, dict, str]] = []
        self.results: list[tuple[bool, str]] = []
        self.text: list[str] = []

    def begin_stream(self):
        pass

    def end_stream(self):
        pass

    def stream_text(self, text):
        self.text.append(text)

    def warn(self, text):
        self.warnings.append(text)

    def print(self, text="", style=None):
        pass

    def info(self, text):
        pass

    def tool_call(self, name, args, summary):
        self.tool_calls.append((name, args, summary))

    def tool_result(self, ok, summary):
        self.results.append((ok, summary))


class ScriptedClient:
    """Yields pre-scripted StreamResults and records the requests."""

    def __init__(self, script):
        self.script = list(script)
        self.calls = []

    def stream_chat(self, model, messages, tools=None, on_text=None, on_warning=None, on_retry=None):
        self.calls.append(
            {
                "model": model,
                "messages": json.loads(json.dumps(messages)),
                "tools": tools,
            }
        )
        result = self.script.pop(0)
        if on_text and result.content:
            on_text(result.content)
        return result


def tc(call_id, name, arguments, index=0):
    return {
        "id": call_id,
        "type": "function",
        "function": {"name": name, "arguments": arguments},
    }


def make_agent(tmp_path: Path, script, **cfg) -> tuple[Agent, ScriptedClient, FakeUI]:
    config = Config(base_url="http://x/v1", api_key="k", proxy_token="p", model="m", **cfg)
    client = ScriptedClient(script)
    ui = FakeUI()
    executor = ToolExecutor(tmp_path, auto_approve=True)
    from thcode.sessions import SessionStore

    agent = Agent(
        config=config,
        client=client,
        executor=executor,
        ui=ui,
        session_store=SessionStore(tmp_path / "sessions"),
        autosave=False,
    )
    return agent, client, ui


# --------------------------------------------------------- argument parsing
def test_parse_arguments_empty_and_dict():
    assert parse_tool_arguments("") == ({}, None)
    assert parse_tool_arguments(None) == ({}, None)
    assert parse_tool_arguments({"a": 1}) == ({"a": 1}, None)


def test_parse_arguments_strips_code_fence():
    raw = '```json\n{"path": "a.py"}\n```'
    args, error = parse_tool_arguments(raw)
    assert error is None
    assert args == {"path": "a.py"}


def test_parse_arguments_truncated_json_reports_error():
    args, error = parse_tool_arguments('{"path": "a.py"')
    assert args == {}
    assert error is not None
    assert "合法 JSON" in error


def test_parse_arguments_non_object_reports_error():
    args, error = parse_tool_arguments("[1, 2, 3]")
    assert args == {}
    assert error is not None
    assert "JSON 对象" in error


# ------------------------------------------------------------- agent loop
def test_agent_executes_tool_then_answers(tmp_path):
    (tmp_path / "a.txt").write_text("hello\n")
    script = [
        StreamResult(content="", tool_calls=[tc("call_1", "read_file", '{"path": "a.txt"}')]),
        StreamResult(content="文件内容是 hello。", tool_calls=[]),
    ]
    agent, client, ui = make_agent(tmp_path, script)
    final = agent.run_turn("看看 a.txt")

    assert final == "文件内容是 hello。"
    assert ui.tool_calls and ui.tool_calls[0][0] == "read_file"
    # Second request must carry the assistant tool_calls and the tool result.
    second_messages = client.calls[1]["messages"]
    roles = [m["role"] for m in second_messages]
    assert roles == ["system", "user", "assistant", "tool"]
    assert second_messages[2]["tool_calls"][0]["id"] == "call_1"
    assert second_messages[3]["tool_call_id"] == "call_1"
    assert "hello" in second_messages[3]["content"]


def test_agent_returns_tool_error_to_model_for_self_correction(tmp_path):
    script = [
        StreamResult(
            content="",
            tool_calls=[tc("call_1", "read_file", '{"path": "missing.txt"')],
        ),
        StreamResult(content="抱歉，路径参数格式有误，已修正。", tool_calls=[]),
    ]
    agent, client, ui = make_agent(tmp_path, script)
    final = agent.run_turn("读一下 missing.txt")

    assert "修正" in final
    tool_msg = client.calls[1]["messages"][-1]
    assert tool_msg["role"] == "tool"
    assert tool_msg["content"].startswith("ERROR:")
    assert "合法 JSON" in tool_msg["content"]
    assert ui.results and ui.results[0][0] is False


def test_agent_unknown_tool_error_is_returned_not_crashed(tmp_path):
    script = [
        StreamResult(content="", tool_calls=[tc("c1", "not_a_tool", "{}")]),
        StreamResult(content="done", tool_calls=[]),
    ]
    agent, client, _ = make_agent(tmp_path, script)
    assert agent.run_turn("x") == "done"
    assert "未知工具" in client.calls[1]["messages"][-1]["content"]


def test_agent_parallel_tool_calls_in_one_message(tmp_path):
    (tmp_path / "a.txt").write_text("A")
    (tmp_path / "b.txt").write_text("B")
    script = [
        StreamResult(
            content="",
            tool_calls=[
                tc("c1", "read_file", '{"path": "a.txt"}'),
                tc("c2", "read_file", '{"path": "b.txt"}'),
            ],
        ),
        StreamResult(content="done", tool_calls=[]),
    ]
    agent, client, _ = make_agent(tmp_path, script)
    agent.run_turn("read both")
    tool_messages = [m for m in client.calls[1]["messages"] if m["role"] == "tool"]
    assert [m["tool_call_id"] for m in tool_messages] == ["c1", "c2"]


def test_agent_stops_after_max_rounds(tmp_path):
    config_extra = {"max_tool_rounds": 2}
    script = [
        StreamResult(content="", tool_calls=[tc("c1", "run_shell", '{"cmd": "echo 1"}')]),
        StreamResult(content="", tool_calls=[tc("c2", "run_shell", '{"cmd": "echo 2"}')]),
        StreamResult(content="", tool_calls=[tc("c3", "run_shell", '{"cmd": "echo 3"}')]),
        StreamResult(content="总结：停止调用工具。", tool_calls=[]),
    ]
    agent, client, ui = make_agent(tmp_path, script, **config_extra)
    final = agent.run_turn("loop forever")

    assert final == "总结：停止调用工具。"
    assert len(client.calls) == 4
    assert any("最大工具调用轮次" in w for w in ui.warnings)
    # The wrap-up request must not offer tools.
    assert client.calls[-1]["tools"] is None


def test_agent_reset_clears_history(tmp_path):
    script = [
        StreamResult(content="hi", tool_calls=[]),
        StreamResult(content="hi again", tool_calls=[]),
    ]
    agent, client, _ = make_agent(tmp_path, script)
    agent.run_turn("one")
    agent.reset()
    agent.run_turn("two")
    assert [m["role"] for m in client.calls[1]["messages"]] == ["system", "user"]
