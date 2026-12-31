"""OpenAI-compatible Chat Completions client with SSE streaming and retries."""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Iterable, Iterator

import httpx

from .config import chat_completions_url

RETRYABLE_STATUS = {408, 409, 425, 429, 500, 502, 503, 504}


class GatewayError(Exception):
    """A non-retryable or retry-exhausted gateway/network error."""

    def __init__(self, message: str, status: int | None = None, hint: str = ""):
        self.status = status
        self.hint = hint
        text = message if not hint else f"{message}\n提示：{hint}"
        super().__init__(text)


def describe_http_error(status: int, body: str = "") -> tuple[str, str]:
    """Return (message, hint) for a gateway HTTP status code."""
    snippet = body.strip()[:500].replace("\n", " ")
    if status == 401:
        return (
            "认证失败 (HTTP 401)：API Key 无效或缺失。",
            "检查 TOKENHUB_API_KEY 或 ~/.thcode/config.toml 中的 api_key。",
        )
    if status == 403:
        return (
            "网关拒绝访问 (HTTP 403)：通常是 X-Proxy-Token 边缘鉴权失败。",
            "检查 X-Proxy-Token（环境变量 TOKENHUB_PROXY_TOKEN 或 config.toml 中的 proxy_token）；"
            "若响应体为空且 server 为 Caddy，也请确认当前出口 IP 是否在网关白名单内。",
        )
    if status == 404:
        return (
            "接口路由不存在 (HTTP 404)。",
            "检查 BASE_URL（默认 https://tokenhub.susu-ai.xyz/v1）与模型名是否正确。",
        )
    if status == 429:
        return ("请求被限流 (HTTP 429)。", "已做退避重试；若持续失败请稍后再试。")
    if 500 <= status < 600:
        return (
            f"网关服务端错误 (HTTP {status})。",
            "已做退避重试；若持续出现请联系网关管理员。",
        )
    msg = f"请求失败 (HTTP {status})。"
    if snippet:
        msg += f" 响应：{snippet}"
    return msg, ""


@dataclass
class Usage:
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0

    def add(self, other: "Usage") -> None:
        self.prompt_tokens += other.prompt_tokens
        self.completion_tokens += other.completion_tokens
        self.total_tokens += other.total_tokens

    @property
    def is_empty(self) -> bool:
        return self.prompt_tokens == 0 and self.completion_tokens == 0 and self.total_tokens == 0

    def format(self) -> str:
        return (
            f"tokens: prompt={self.prompt_tokens} "
            f"completion={self.completion_tokens} total={self.total_tokens}"
        )


def parse_usage(raw: Any) -> Usage | None:
    if not isinstance(raw, dict):
        return None
    def _int(value: Any) -> int:
        try:
            return int(value)
        except (TypeError, ValueError):
            return 0

    prompt = _int(raw.get("prompt_tokens"))
    completion = _int(raw.get("completion_tokens"))
    total = _int(raw.get("total_tokens")) or prompt + completion
    usage = Usage(prompt, completion, total)
    return None if usage.is_empty else usage


@dataclass
class StreamResult:
    content: str = ""
    tool_calls: list[dict[str, Any]] = field(default_factory=list)
    finish_reason: str | None = None
    usage: Usage | None = None


def iter_sse_payloads(lines: Iterable[str]) -> Iterator[str]:
    """Yield data payloads from SSE lines, joining multi-line events."""
    data_lines: list[str] = []
    for raw in lines:
        line = raw.rstrip("\r\n")
        if line.startswith("data:"):
            data_lines.append(line[5:].lstrip(" "))
        elif line == "" and data_lines:
            yield "\n".join(data_lines)
            data_lines = []
        # Ignore comments (": ...") and event:/id:/retry: fields.
    if data_lines:
        yield "\n".join(data_lines)


def _accumulate_text(current: str, fragment: str) -> str:
    if not fragment:
        return current
    if not current:
        return fragment
    # Some gateways repeat the full id/name on every chunk; avoid duplicating it.
    if fragment == current or current.endswith(fragment):
        return current
    return current + fragment


class ToolCallAccumulator:
    """Merge streamed tool_call delta fragments by ``index``."""

    def __init__(self) -> None:
        self._calls: dict[int, dict[str, Any]] = {}

    def add_deltas(self, deltas: list[dict[str, Any]]) -> None:
        for delta in deltas:
            if not isinstance(delta, dict):
                continue
            idx = delta.get("index", 0)
            if not isinstance(idx, int):
                try:
                    idx = int(idx)
                except (TypeError, ValueError):
                    idx = 0
            entry = self._calls.setdefault(
                idx,
                {"id": "", "type": "function", "function": {"name": "", "arguments": ""}},
            )
            call_id = delta.get("id")
            if isinstance(call_id, str) and call_id:
                entry["id"] = _accumulate_text(entry["id"], call_id)
            if delta.get("type"):
                entry["type"] = delta["type"]
            fn = delta.get("function")
            if isinstance(fn, dict):
                if isinstance(fn.get("name"), str):
                    entry["function"]["name"] = _accumulate_text(
                        entry["function"]["name"], fn["name"]
                    )
                if isinstance(fn.get("arguments"), str):
                    entry["function"]["arguments"] += fn["arguments"]

    def result(self) -> list[dict[str, Any]]:
        calls: list[dict[str, Any]] = []
        for idx in sorted(self._calls):
            entry = self._calls[idx]
            if not entry["id"]:
                entry["id"] = f"call_{idx}"
            calls.append(entry)
        return calls


class TokenHubClient:
    def __init__(
        self,
        base_url: str,
        api_key: str,
        proxy_token: str,
        timeout: float = 120.0,
        max_retries: int = 3,
        retry_base_delay: float = 1.0,
        transport: httpx.BaseTransport | None = None,
        sleep_fn: Callable[[float], None] | None = None,
    ) -> None:
        self.url = chat_completions_url(base_url)
        self.api_key = api_key
        self.proxy_token = proxy_token
        self.timeout = timeout
        self.max_retries = max_retries
        self.retry_base_delay = retry_base_delay
        self._sleep = sleep_fn or time.sleep
        self.include_usage = True
        self._client = httpx.Client(timeout=timeout, transport=transport)

    def close(self) -> None:
        self._client.close()

    def headers(self) -> dict[str, str]:
        headers = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {self.api_key}",
        }
        if self.proxy_token:
            headers["X-Proxy-Token"] = self.proxy_token
        return headers

    def _delay_for(self, attempt: int, retry_after: str | None = None) -> float:
        if retry_after:
            try:
                return min(float(retry_after), 30.0)
            except ValueError:
                pass
        return min(self.retry_base_delay * (2 ** attempt), 30.0)

    def request_stream(
        self,
        payload: dict[str, Any],
        on_text: Callable[[str], None] | None = None,
        on_warning: Callable[[str], None] | None = None,
    ) -> StreamResult:
        """Single streaming attempt: stream one response into a StreamResult."""
        acc = ToolCallAccumulator()
        content_parts: list[str] = []
        finish_reason: str | None = None
        usage: Usage | None = None

        with self._client.stream(
            "POST", self.url, headers=self.headers(), json=payload
        ) as response:
            if response.status_code >= 400:
                body = response.read().decode("utf-8", errors="replace")
                message, hint = describe_http_error(response.status_code, body)
                exc = GatewayError(message, status=response.status_code, hint=hint)
                exc.retryable = response.status_code in RETRYABLE_STATUS  # type: ignore[attr-defined]
                exc.retry_after = response.headers.get("Retry-After")  # type: ignore[attr-defined]
                exc.body = body  # type: ignore[attr-defined]
                raise exc

            for payload_text in iter_sse_payloads(response.iter_lines()):
                if payload_text == "[DONE]":
                    break
                if not payload_text.strip():
                    continue
                try:
                    chunk = json.loads(payload_text)
                except json.JSONDecodeError:
                    if on_warning:
                        on_warning(f"忽略无法解析的 SSE 数据块：{payload_text[:120]}")
                    continue
                if not isinstance(chunk, dict):
                    continue
                chunk_usage = parse_usage(chunk.get("usage"))
                if chunk_usage is not None:
                    usage = chunk_usage
                choices = chunk.get("choices") or []
                if not choices:
                    continue
                choice = choices[0] or {}
                delta = choice.get("delta") or {}
                if not isinstance(delta, dict):
                    delta = {}
                text = delta.get("content")
                if isinstance(text, str) and text:
                    content_parts.append(text)
                    if on_text:
                        on_text(text)
                tool_deltas = delta.get("tool_calls")
                if isinstance(tool_deltas, list):
                    acc.add_deltas(tool_deltas)
                fr = choice.get("finish_reason")
                if fr:
                    finish_reason = fr

        return StreamResult(
            content="".join(content_parts),
            tool_calls=acc.result(),
            finish_reason=finish_reason,
            usage=usage,
        )

    def stream_chat(
        self,
        model: str,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
        on_text: Callable[[str], None] | None = None,
        on_warning: Callable[[str], None] | None = None,
        on_retry: Callable[[str], None] | None = None,
    ) -> StreamResult:
        """Send a streaming chat completion request with bounded retries.

        Requests ``stream_options: {"include_usage": true}`` so the gateway
        reports token usage. If the gateway rejects that field with HTTP 400,
        the option is dropped for the rest of this client's lifetime.
        """
        payload: dict[str, Any] = {
            "model": model,
            "messages": messages,
            "stream": True,
        }
        if tools:
            payload["tools"] = tools
        if self.include_usage:
            payload["stream_options"] = {"include_usage": True}

        last_error: GatewayError | None = None
        attempt = 0
        while attempt <= self.max_retries:
            try:
                return self.request_stream(payload, on_text=on_text, on_warning=on_warning)
            except GatewayError as exc:
                last_error = exc
                if self._maybe_disable_usage(payload, exc, on_warning):
                    # Retry immediately without stream_options (does not consume a retry).
                    continue
                if not getattr(exc, "retryable", False) or attempt >= self.max_retries:
                    raise
                delay = self._delay_for(attempt, getattr(exc, "retry_after", None))
                if on_retry:
                    on_retry(f"{exc} 将在 {delay:.1f}s 后重试（第 {attempt + 1}/{self.max_retries} 次）")
                self._sleep(delay)
                attempt += 1
            except (httpx.TransportError, httpx.TimeoutException) as exc:
                last_error = GatewayError(
                    f"网络错误：{type(exc).__name__}: {exc}",
                    hint="检查网络连接、代理或 BASE_URL 是否可达。",
                )
                if attempt >= self.max_retries:
                    raise last_error from exc
                delay = self._delay_for(attempt)
                if on_retry:
                    on_retry(f"网络异常，将在 {delay:.1f}s 后重试（第 {attempt + 1}/{self.max_retries} 次）")
                self._sleep(delay)
                attempt += 1

        assert last_error is not None
        raise last_error

    def _maybe_disable_usage(
        self,
        payload: dict[str, Any],
        exc: GatewayError,
        on_warning: Callable[[str], None] | None,
    ) -> bool:
        """If a 400 was caused by stream_options, drop it and return True."""
        if exc.status != 400 or "stream_options" not in payload:
            return False
        body = getattr(exc, "body", "") or ""
        lowered = body.lower()
        mentions_option = any(
            key in lowered
            for key in ("stream_options", "include_usage", "stream option", "unknown field", "unrecognized")
        )
        if body and not mentions_option:
            return False
        payload.pop("stream_options", None)
        self.include_usage = False
        if on_warning:
            on_warning("网关不支持 stream_options/include_usage（HTTP 400），已降级：本次会话不再请求 token 用量。")
        return True
