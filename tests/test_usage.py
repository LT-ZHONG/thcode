"""Tests for token usage tracking and 400 stream_options downgrade."""

from __future__ import annotations

import json

import httpx
import pytest

from thcode.agent import Agent
from thcode.client import (
    GatewayError,
    StreamResult,
    TokenHubClient,
    Usage,
    parse_usage,
)
from thcode.config import Config
from thcode.tools import ToolExecutor


def sse(chunks, done=True):
    lines = []
    for c in chunks:
        data = c if isinstance(c, str) else json.dumps(c, ensure_ascii=False)
        lines.append(f"data: {data}\n\n")
    if done:
        lines.append("data: [DONE]\n\n")
    return "".join(lines).encode()


def chunk(delta, finish_reason=None):
    return {"object": "chat.completion.chunk", "choices": [{"index": 0, "delta": delta, "finish_reason": finish_reason}]}


def usage_chunk(prompt=10, completion=5, total=15):
    return {
        "object": "chat.completion.chunk",
        "choices": [],
        "usage": {"prompt_tokens": prompt, "completion_tokens": completion, "total_tokens": total},
    }


def make_client(handler, **kwargs):
    kwargs.setdefault("sleep_fn", lambda _: None)
    return TokenHubClient(
        base_url="https://tokenhub.example/v1",
        api_key="sk",
        proxy_token="px",
        transport=httpx.MockTransport(handler),
        **kwargs,
    )


# ------------------------------------------------------------------ parsing
def test_parse_usage_variants():
    assert parse_usage(None) is None
    assert parse_usage({}) is None
    assert parse_usage({"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}) is None
    u = parse_usage({"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15})
    assert (u.prompt_tokens, u.completion_tokens, u.total_tokens) == (10, 5, 15)
    # total_tokens missing -> derived from prompt+completion
    u2 = parse_usage({"prompt_tokens": 10, "completion_tokens": 5})
    assert u2.total_tokens == 15
    # string values tolerated
    u3 = parse_usage({"prompt_tokens": "10", "completion_tokens": "5"})
    assert u3.total_tokens == 15


def test_usage_add_and_format():
    a = Usage(10, 5, 15)
    a.add(Usage(3, 2, 5))
    assert (a.prompt_tokens, a.completion_tokens, a.total_tokens) == (13, 7, 20)
    assert "prompt=13" in a.format() and "completion=7" in a.format() and "total=20" in a.format()


# ------------------------------------------------------------ stream parsing
def test_stream_parses_usage_from_final_chunk():
    seen = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen["body"] = json.loads(request.content)
        return httpx.Response(
            200,
            content=sse(
                [
                    chunk({"content": "hi"}),
                    chunk({}, "stop"),
                    usage_chunk(12, 8, 20),
                ]
            ),
        )

    client = make_client(handler)
    result = client.stream_chat("m", [{"role": "user", "content": "x"}])
    assert result.content == "hi"
    assert result.usage == Usage(12, 8, 20)
    # request asked for usage reporting
    assert seen["body"]["stream_options"] == {"include_usage": True}


def test_stream_without_usage_leaves_usage_none():
    def handler(request):
        return httpx.Response(200, content=sse([chunk({"content": "hi"}, "stop")]))

    result = make_client(handler).stream_chat("m", [{"role": "user", "content": "x"}])
    assert result.usage is None


# --------------------------------------------------------------- 400 downgrade
def test_400_on_stream_options_retries_without_it_and_sticks():
    bodies = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        bodies.append(body)
        if "stream_options" in body:
            return httpx.Response(
                400, text='{"error": {"message": "unknown field: stream_options"}}'
            )
        return httpx.Response(
            200,
            content=sse([chunk({"content": "ok"}, "stop"), usage_chunk(1, 1, 2)]),
        )

    warnings = []
    client = make_client(handler, max_retries=0)
    result = client.stream_chat("m", [{"role": "user", "content": "x"}], on_warning=warnings.append)
    assert result.content == "ok"
    assert len(bodies) == 2
    assert "stream_options" in bodies[0]
    assert "stream_options" not in bodies[1]
    assert client.include_usage is False
    assert warnings and "stream_options" in warnings[0]

    # Subsequent calls must not send stream_options again.
    client.stream_chat("m", [{"role": "user", "content": "y"}])
    assert "stream_options" not in bodies[-1]


def test_400_unrelated_field_is_not_downgraded():
    bodies = []

    def handler(request):
        bodies.append(json.loads(request.content))
        return httpx.Response(400, text='{"error": {"message": "model not found"}}')

    client = make_client(handler, max_retries=0)
    with pytest.raises(GatewayError) as info:
        client.stream_chat("m", [{"role": "user", "content": "x"}])
    assert info.value.status == 400
    assert len(bodies) == 1  # no silent retry
    assert client.include_usage is True


def test_400_empty_body_is_downgraded_optimistically():
    bodies = []

    def handler(request):
        bodies.append(json.loads(request.content))
        if "stream_options" in bodies[-1]:
            return httpx.Response(400, text="")
        return httpx.Response(200, content=sse([chunk({"content": "ok"}, "stop")]))

    client = make_client(handler, max_retries=0)
    result = client.stream_chat("m", [{"role": "user", "content": "x"}])
    assert result.content == "ok"
    assert len(bodies) == 2
    assert "stream_options" not in bodies[1]


# ------------------------------------------------------------- agent totals
class ScriptedClient:
    def __init__(self, script):
        self.script = list(script)

    def stream_chat(self, model, messages, tools=None, on_text=None, **kw):
        return self.script.pop(0)


class UsageUI:
    def __init__(self):
        self.reports = []

    def __getattr__(self, name):
        if name == "usage":
            return lambda turn, session=None: self.reports.append((turn, session))
        return lambda *a, **k: None


def test_agent_accumulates_and_reports_usage_per_turn(tmp_path):
    client = ScriptedClient(
        [
            StreamResult(
                content="",
                tool_calls=[{"id": "c1", "type": "function", "function": {"name": "read_file", "arguments": '{"path": "a.txt"}'}}],
                usage=Usage(100, 10, 110),
            ),
            StreamResult(content="done", usage=Usage(200, 20, 220)),
            StreamResult(content="again", usage=Usage(50, 5, 55)),
        ]
    )
    (tmp_path / "a.txt").write_text("hello")
    ui = UsageUI()
    agent = Agent(
        config=Config(api_key="k", proxy_token="p"),
        client=client,
        executor=ToolExecutor(tmp_path, auto_approve=True),
        ui=ui,
        autosave=False,
    )
    agent.run_turn("first")
    # two API calls in one turn -> summed in turn usage
    assert agent.turn_usage == Usage(300, 30, 330)
    assert agent.session_usage == Usage(300, 30, 330)
    assert ui.reports[-1][0] == Usage(300, 30, 330)

    agent.run_turn("second")
    assert agent.turn_usage == Usage(50, 5, 55)
    assert agent.session_usage == Usage(350, 35, 385)
    assert ui.reports[-1][1] == Usage(350, 35, 385)


def test_agent_without_usage_does_not_report(tmp_path):
    client = ScriptedClient([StreamResult(content="hi")])
    ui = UsageUI()
    agent = Agent(
        config=Config(api_key="k", proxy_token="p"),
        client=client,
        executor=ToolExecutor(tmp_path, auto_approve=True),
        ui=ui,
        autosave=False,
    )
    agent.run_turn("q")
    assert ui.reports == []
