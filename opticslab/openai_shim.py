"""Zero-dependency stdlib OpenAI-compatible client shim.

Allows OpticsLab workers and the built-in eval runner to talk to any OpenAI-compatible
`/v1/chat/completions` endpoint (including the internal MCP loopback bridge, OpenAI,
vLLM, SGLang, OpenRouter, DeepSeek, etc.) without bundling `openai`, `httpx`, or `pydantic`.
"""
from __future__ import annotations

import email.utils
import json
import sys
import time
import types
import urllib.error
import urllib.request
from typing import Any

# Provider-specific fields that must be sent back unchanged in the assistant message for multi-turn tool
# use to keep working (Gemini `extra_content.google.thought_signature`, OpenRouter `reasoning_details`).
_ECHO_MESSAGE_FIELDS = ("reasoning_details", "extra_content")
_ECHO_TOOL_CALL_FIELDS = ("extra_content",)


class _FunctionCall:
    def __init__(self, name: str, arguments: str):
        self.name = name
        self.arguments = arguments

    def model_dump(self, exclude_none: bool = False) -> dict[str, Any]:
        return {"name": self.name, "arguments": self.arguments}


class _ToolCall:
    def __init__(self, id: str, name: str, arguments: str, type: str = "function", extra: dict[str, Any] | None = None):
        self.id = id
        self.type = type
        self.function = _FunctionCall(name=name, arguments=arguments)
        self._extra = dict(extra or {})

    def model_dump(self, exclude_none: bool = False) -> dict[str, Any]:
        d = {
            "id": self.id,
            "type": self.type,
            "function": self.function.model_dump(exclude_none=exclude_none),
        }
        d.update(self._extra)
        return d


class _Message:
    def __init__(self, raw: dict[str, Any]):
        self._raw = dict(raw)
        self.role = raw.get("role", "assistant")
        self.content = raw.get("content")
        self.reasoning_content = raw.get("reasoning_content")
        tcs = raw.get("tool_calls") or []
        self.tool_calls = (
            [
                _ToolCall(
                    id=tc.get("id") or f"call_{i}",
                    name=(tc.get("function") or {}).get("name", ""),
                    arguments=(tc.get("function") or {}).get("arguments", "{}"),
                    type=tc.get("type", "function"),
                    extra={k: tc[k] for k in _ECHO_TOOL_CALL_FIELDS if tc.get(k) is not None},
                )
                for i, tc in enumerate(tcs)
            ]
            if tcs
            else None
        )

    def model_dump(self, exclude_none: bool = False) -> dict[str, Any]:
        d: dict[str, Any] = {"role": self.role}
        if self.content is not None or not exclude_none:
            d["content"] = self.content
        if self.tool_calls is not None:
            d["tool_calls"] = [tc.model_dump(exclude_none=exclude_none) for tc in self.tool_calls]
        elif not exclude_none:
            d["tool_calls"] = None
        if self.reasoning_content is not None:
            d["reasoning_content"] = self.reasoning_content
        for k in _ECHO_MESSAGE_FIELDS:
            if self._raw.get(k) is not None:
                d[k] = self._raw[k]
        return d


class _Choice:
    def __init__(self, raw: dict[str, Any]):
        self.index = raw.get("index", 0)
        self.message = _Message(raw.get("message") or {})
        self.finish_reason = raw.get("finish_reason")


class _PromptTokensDetails:
    def __init__(self, raw: dict[str, Any] | None):
        raw = raw or {}
        self.cached_tokens = int(raw.get("cached_tokens") or 0)


class _Usage:
    def __init__(self, raw: dict[str, Any]):
        self.prompt_tokens = int(raw.get("prompt_tokens") or 0)
        self.completion_tokens = int(raw.get("completion_tokens") or 0)
        self.total_tokens = int(raw.get("total_tokens") or (self.prompt_tokens + self.completion_tokens))
        self.prompt_tokens_details = _PromptTokensDetails(raw.get("prompt_tokens_details"))


class _ChatCompletion:
    def __init__(self, raw: dict[str, Any]):
        self._raw = raw
        self.id = raw.get("id", "")
        self.model = raw.get("model", "")
        self.choices = [_Choice(c) for c in (raw.get("choices") or [])]
        self.usage = _Usage(raw["usage"]) if isinstance(raw.get("usage"), dict) else None


def _retry_after_seconds(headers: Any) -> float | None:
    """Parse a `Retry-After` header (delta-seconds or HTTP-date)."""
    value = headers.get("Retry-After") if headers is not None else None
    if not value:
        return None
    value = value.strip()
    try:
        return max(0.0, float(value))
    except ValueError:
        pass
    try:
        when = email.utils.parsedate_to_datetime(value)
    except (TypeError, ValueError):
        return None
    if when is None:
        return None
    return max(0.0, when.timestamp() - time.time())


class OpenAIHTTPError(RuntimeError):
    def __init__(self, status_code: int, message: str, body: str = ""):
        super().__init__(f"HTTP {status_code}: {message}")
        self.status_code = status_code
        self.body = body


class _Completions:
    def __init__(self, client: "OpenAI"):
        self._client = client

    def create(self, **kwargs: Any) -> _ChatCompletion:
        timeout = kwargs.pop("timeout", self._client.timeout)
        extra_body = kwargs.pop("extra_body", None)
        extra_headers = kwargs.pop("extra_headers", None)
        payload = {k: v for k, v in kwargs.items() if v is not None}
        if isinstance(extra_body, dict):
            payload.update(extra_body)

        url = self._client.base_url.rstrip("/") + "/chat/completions"
        headers = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {self._client.api_key}",
        }
        if self._client.default_headers:
            headers.update(self._client.default_headers)
        if extra_headers:
            headers.update(extra_headers)

        data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        max_retries = self._client.max_retries
        last_err: Exception | None = None
        for attempt in range(max_retries + 1):
            req = urllib.request.Request(url, data=data, headers=headers, method="POST")
            try:
                with urllib.request.urlopen(req, timeout=timeout) as resp:
                    raw = json.loads(resp.read().decode("utf-8"))
                return _ChatCompletion(raw)
            except urllib.error.HTTPError as e:
                body = ""
                try:
                    body = e.read().decode("utf-8", errors="replace")[:1000]
                except Exception:
                    pass
                last_err = OpenAIHTTPError(e.code, body or str(e), body=body)
                if e.code in (429, 500, 502, 503, 504) and attempt < max_retries:
                    delay = min(2.0 * (2**attempt), 20.0)
                    retry_after = _retry_after_seconds(e.headers)
                    if retry_after is not None:  # honour the provider's hint, within reason
                        delay = min(max(delay, retry_after), 120.0)
                    time.sleep(delay)
                    continue
                raise last_err from e
            except Exception as e:
                last_err = e
                if attempt < max_retries:
                    time.sleep(min(1.5 * (2**attempt), 15.0))
                    continue
                raise
        assert last_err is not None
        raise last_err


class _Chat:
    def __init__(self, client: "OpenAI"):
        self.completions = _Completions(client)


class OpenAI:
    """Minimal OpenAI-compatible client implemented purely with Python stdlib."""

    def __init__(
        self,
        api_key: str | None = None,
        base_url: str | None = None,
        default_headers: dict[str, str] | None = None,
        timeout: float = 600.0,
        max_retries: int = 2,
    ):
        self.api_key = api_key or "dummy"
        self.base_url = base_url or "https://api.openai.com/v1"
        self.default_headers = dict(default_headers or {})
        self.timeout = float(timeout)
        self.max_retries = int(max_retries)
        self.chat = _Chat(self)


def install_openai_shim() -> None:
    """Register this stdlib shim as `openai` in `sys.modules` for zero-dep workers."""
    mod = types.ModuleType("openai")
    mod.OpenAI = OpenAI  # type: ignore[attr-defined]
    mod.APIError = OpenAIHTTPError  # type: ignore[attr-defined]
    sys.modules["openai"] = mod
