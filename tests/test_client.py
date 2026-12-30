"""Tests for SSE parsing, tool_calls fragment merging, and retry/error handling."""

from __future__ import annotations

import json

import httpx
import pytest

from thcode.client import (
    GatewayError,
    TokenHubClient,
    ToolCallAccumulator,
    describe_http_error,
    iter_sse_payloads,
)


def sse(chunks: list[dict | str], done: bool = True) -> bytes:
    lines = []
    for chunk in chunks:
        data = chunk if isinstance(chunk, str) else json.dumps(chunk, ensure_ascii=False)
        lines.append(f"data: {data}\n\n")
    if done:
        lines.append("data: [DONE]\n\n")
    return "".join(lines).encode("utf-8")


def chunk(delta: dict, finish_reason=None) -> dict:
    return {
        "id": "chatcmpl-test",
        "object": "chat.completion.chunk",
        "choices": [{"index": 0, "delta": delta, "finish_reason": finish_reason}],
    }


def make_client(handler, **kwargs) -> TokenHubClient:
    transport = httpx.MockTransport(handler)
    kwargs.setdefault("sleep_fn", lambda _: None)
    return TokenHubClient(
        base_url="https://tokenhub.example/v1",
        api_key="sk-test",
        proxy_token="proxy-test",
        transport=transport,
        **kwargs,
    )


def test_headers_include_proxy_token_and_bearer():
    seen = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen["headers"] = request.headers
        seen["url"] = str(request.url)
        return httpx.Response(200, content=sse([chunk({"content": "ok"}, "stop")]))

    client = make_client(handler)
    client.stream_chat("openai/gpt-6.2-sol", [{"role": "user", "content": "hi"}])

    assert seen["url"] == "https://tokenhub.example/v1/chat/completions"
    assert seen["headers"]["authorization"] == "Bearer sk-test"
    assert seen["headers"]["x-proxy-token"] == "proxy-test"
    assert seen["headers"]["content-type"] == "application/json"


def test_base_url_without_v1_gets_v1_path():
    seen = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen["url"] = str(request.url)
        return httpx.Response(200, content=sse([chunk({"content": "ok"}, "stop")]))

    client = TokenHubClient(
        base_url="https://tokenhub.example",
        api_key="k",
        proxy_token="p",
        transport=httpx.MockTransport(handler),
    )
    client.stream_chat("m", [{"role": "user", "content": "hi"}])
    assert seen["url"] == "https://tokenhub.example/v1/chat/completions"


def test_stream_content_and_streamed_tool_calls_merged_by_index():
    chunks = [
        chunk({"role": "assistant", "content": "Hel"}),
        chunk({"content": "lo"}),
        chunk(
            {
                "tool_calls": [
                    {
                        "index": 0,
                        "id": "call_",
                        "type": "function",
                        "function": {"name": "read_", "arguments": '{"pa'},
                    }
                ]
            }
        ),
        chunk(
            {
                "tool_calls": [
                    {
                        "index": 1,
                        "id": "call_b",
                        "type": "function",
                        "function": {"name": "run_shell", "arguments": ""},
                    }
                ]
            }
        ),
        chunk(
            {
                "tool_calls": [
                    {
                        "index": 0,
                        "id": "123",
                        "function": {"name": "file", "arguments": 'th": "a.py"}'},
                    }
                ]
            }
        ),
        chunk(
            {
                "tool_calls": [
                    {
                        "index": 1,
                        "function": {"arguments": '{"cmd": "ls"}'},
                    }
                ]
            }
        ),
        chunk({}, "tool_calls"),
    ]

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, content=sse(chunks))

    client = make_client(handler)
    received = []
    result = client.stream_chat(
        "openai/gpt-6.2-sol", [{"role": "user", "content": "hi"}], on_text=received.append
    )

    assert result.content == "Hello"
    assert "".join(received) == "Hello"
    assert result.finish_reason == "tool_calls"
    assert len(result.tool_calls) == 2

    first, second = result.tool_calls
    assert first["id"] == "call_123"
    assert first["function"]["name"] == "read_file"
    assert json.loads(first["function"]["arguments"]) == {"path": "a.py"}
    assert second["id"] == "call_b"
    assert second["function"]["name"] == "run_shell"
    assert json.loads(second["function"]["arguments"]) == {"cmd": "ls"}


def test_repeated_id_and_name_from_gateway_not_duplicated():
    acc = ToolCallAccumulator()
    acc.add_deltas([{"index": 0, "id": "call_1", "function": {"name": "read_file", "arguments": "{"}}])
    acc.add_deltas([{"index": 0, "id": "call_1", "function": {"name": "read_file", "arguments": '"path":"x"}'}}])
    calls = acc.result()
    assert len(calls) == 1
    assert calls[0]["id"] == "call_1"
    assert calls[0]["function"]["name"] == "read_file"
    assert json.loads(calls[0]["function"]["arguments"]) == {"path": "x"}


def test_missing_id_gets_generated_and_numeric_index_string():
    acc = ToolCallAccumulator()
    acc.add_deltas([{"index": "2", "function": {"name": "read_file", "arguments": "{}"}}])
    calls = acc.result()
    assert calls[0]["id"] == "call_2"


def test_sse_parser_ignores_comments_and_multiline_data():
    lines = [
        ": keep-alive",
        "event: message",
        'data: {"a":',
        'data: 1}',
        "",
        'data: [DONE]',
        "",
    ]
    payloads = list(iter_sse_payloads(lines))
    assert payloads == ['{"a":\n1}', "[DONE]"]


def test_malformed_sse_json_is_skipped_with_warning():
    body = sse(["{not json", chunk({"content": "ok"}, "stop")])

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, content=body)

    client = make_client(handler)
    warnings: list[str] = []
    result = client.stream_chat(
        "m", [{"role": "user", "content": "hi"}], on_warning=warnings.append
    )
    assert result.content == "ok"
    assert warnings and "无法解析" in warnings[0]


def test_retry_on_429_then_success():
    attempts = {"n": 0}
    sleeps: list[float] = []

    def handler(request: httpx.Request) -> httpx.Response:
        attempts["n"] += 1
        if attempts["n"] < 3:
            return httpx.Response(429, headers={"Retry-After": "0.5"}, text="slow down")
        return httpx.Response(200, content=sse([chunk({"content": "ok"}, "stop")]))

    client = make_client(handler, max_retries=3, sleep_fn=sleeps.append)
    result = client.stream_chat("m", [{"role": "user", "content": "hi"}])
    assert result.content == "ok"
    assert attempts["n"] == 3
    assert sleeps == [0.5, 0.5]


def test_retry_on_500_exhausted_raises_gateway_error():
    attempts = {"n": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        attempts["n"] += 1
        return httpx.Response(502, text="bad gateway")

    client = make_client(handler, max_retries=2)
    with pytest.raises(GatewayError) as info:
        client.stream_chat("m", [{"role": "user", "content": "hi"}])
    assert info.value.status == 502
    assert attempts["n"] == 3


def test_retry_on_network_error():
    attempts = {"n": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        attempts["n"] += 1
        if attempts["n"] == 1:
            raise httpx.ConnectError("boom", request=request)
        return httpx.Response(200, content=sse([chunk({"content": "ok"}, "stop")]))

    client = make_client(handler, max_retries=2)
    assert client.stream_chat("m", [{"role": "user", "content": "hi"}]).content == "ok"
    assert attempts["n"] == 2


@pytest.mark.parametrize("status", [401, 403, 404])
def test_non_retryable_statuses_not_retried_and_have_hints(status):
    attempts = {"n": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        attempts["n"] += 1
        return httpx.Response(status, text="denied")

    client = make_client(handler, max_retries=3)
    with pytest.raises(GatewayError) as info:
        client.stream_chat("m", [{"role": "user", "content": "hi"}])
    assert info.value.status == status
    assert attempts["n"] == 1
    message = str(info.value)
    if status == 403:
        assert "X-Proxy-Token" in message
    elif status == 401:
        assert "API Key" in message
    else:
        assert "BASE_URL" in message


def test_describe_http_error_empty_403_mentions_caddy():
    message, hint = describe_http_error(403, "")
    assert "403" in message
    assert "X-Proxy-Token" in hint
