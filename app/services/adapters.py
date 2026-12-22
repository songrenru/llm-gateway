from __future__ import annotations

import json
import time
from abc import ABC, abstractmethod
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

from app.config import ProviderConfig
from app.core.errors import GatewayError, StructuredOutputError
from app.services.usage import usage_from_payload

CLIENT_APIS = ("chat", "responses")


@dataclass
class AdapterContext:
    """一次上游调用的上下文：客户端协议 + 模型别名 + 上游模型。"""

    client_api: str
    requested_model: str
    upstream_model: str
    request_id: str = ""
    created: int = field(default_factory=lambda: int(time.time()))


@dataclass
class StreamPiece:
    output: bytes | None = None
    text: str = ""
    usage: tuple[int, int, int] | None = None


class SSEDecoder:
    """增量解析 SSE 帧，返回 (event, data) 列表。"""

    def __init__(self) -> None:
        self._buffer = ""

    def feed(self, chunk: bytes) -> list[tuple[str | None, str]]:
        self._buffer += chunk.decode("utf-8", errors="ignore")
        self._buffer = self._buffer.replace("\r\n", "\n")
        frames: list[tuple[str | None, str]] = []
        while "\n\n" in self._buffer:
            raw, self._buffer = self._buffer.split("\n\n", 1)
            event: str | None = None
            data_lines: list[str] = []
            for line in raw.split("\n"):
                if line.startswith("event:"):
                    event = line[6:].strip()
                elif line.startswith("data:"):
                    data_lines.append(line[5:].strip())
            frames.append((event, "\n".join(data_lines)))
        self._buffer = self._buffer[-65536:]
        return frames


class StreamParser(ABC):
    @abstractmethod
    def feed(self, chunk: bytes) -> list[StreamPiece]:
        """消费一段上游字节，返回要下发给客户端的片段。"""


class OpenAIStreamParser(StreamParser):
    """OpenAI 协议族：字节原样透传，只顺带解析文本增量与用量。"""

    def __init__(self, text_of: Callable[[dict[str, Any]], str]) -> None:
        self._decoder = SSEDecoder()
        self._text_of = text_of

    def feed(self, chunk: bytes) -> list[StreamPiece]:
        text_parts: list[str] = []
        usage: tuple[int, int, int] | None = None
        for _event, data in self._decoder.feed(chunk):
            if not data or data == "[DONE]":
                continue
            try:
                payload = json.loads(data)
            except json.JSONDecodeError:
                continue
            parsed_usage = usage_from_payload(payload.get("response", payload))
            if parsed_usage[0] or parsed_usage[1]:
                usage = parsed_usage
            text = self._text_of(payload)
            if text:
                text_parts.append(text)
        return [StreamPiece(output=chunk, text="".join(text_parts), usage=usage)]


def _content_text(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for part in content:
            if isinstance(part, str):
                parts.append(part)
            elif isinstance(part, dict):
                text = part.get("text")
                if isinstance(text, str):
                    parts.append(text)
        return "".join(parts)
    return ""


class ProviderAdapter(ABC):
    """按上游协议封装鉴权、请求体、返回格式与流式差异。"""

    protocol: str

    @abstractmethod
    def endpoint(self, ctx: AdapterContext) -> str: ...

    @abstractmethod
    def headers(self, provider: ProviderConfig, ctx: AdapterContext) -> dict[str, str]: ...

    @abstractmethod
    def build_body(self, ctx: AdapterContext, body: dict[str, Any], stream: bool) -> dict[str, Any]: ...

    @abstractmethod
    def usage_from_payload(self, payload: dict[str, Any]) -> tuple[int, int, int]: ...

    @abstractmethod
    def extract_text(self, payload: dict[str, Any]) -> str | None: ...

    @abstractmethod
    def to_client_response(self, ctx: AdapterContext, payload: dict[str, Any]) -> dict[str, Any]: ...

    @abstractmethod
    def make_stream_parser(self, ctx: AdapterContext, include_usage: bool) -> StreamParser: ...

    @abstractmethod
    def stream_accept(self) -> str: ...

    def text_from_response(self, payload: dict[str, Any]) -> str:
        text = self.extract_text(payload)
        if text is None:
            raise StructuredOutputError("Could not find textual model output to validate")
        return text


class OpenAICompatibleAdapter(ProviderAdapter):
    """OpenAI 协议族的公共部分：Bearer 鉴权与 usage 结构。"""

    def headers(self, provider: ProviderConfig, ctx: AdapterContext) -> dict[str, str]:
        headers = {
            "Content-Type": "application/json",
            "X-Request-ID": ctx.request_id,
            **provider.extra_headers,
        }
        key = provider.api_key.get_secret_value()
        if key:
            headers["Authorization"] = f"Bearer {key}"
        return headers

    def stream_accept(self) -> str:
        return "text/event-stream"

    def usage_from_payload(self, payload: dict[str, Any]) -> tuple[int, int, int]:
        return usage_from_payload(payload)

    def to_client_response(self, ctx: AdapterContext, payload: dict[str, Any]) -> dict[str, Any]:
        return payload


class OpenAIChatAdapter(OpenAICompatibleAdapter):
    protocol = "openai_chat"

    def endpoint(self, ctx: AdapterContext) -> str:
        return "/v1/chat/completions"

    def build_body(self, ctx: AdapterContext, body: dict[str, Any], stream: bool) -> dict[str, Any]:
        return {**body, "model": ctx.upstream_model, "stream": stream}

    def extract_text(self, payload: dict[str, Any]) -> str | None:
        try:
            content = payload["choices"][0]["message"]["content"]
        except (KeyError, IndexError, TypeError):
            return None
        return content if isinstance(content, str) else None

    def make_stream_parser(self, ctx: AdapterContext, include_usage: bool) -> StreamParser:
        def text_of(payload: dict[str, Any]) -> str:
            choices = payload.get("choices") or []
            if not choices:
                return ""
            content = (choices[0].get("delta") or {}).get("content")
            return content if isinstance(content, str) else ""

        return OpenAIStreamParser(text_of)


class OpenAIResponsesAdapter(OpenAICompatibleAdapter):
    protocol = "openai_responses"

    def endpoint(self, ctx: AdapterContext) -> str:
        return "/v1/responses"

    def build_body(self, ctx: AdapterContext, body: dict[str, Any], stream: bool) -> dict[str, Any]:
        return {**body, "model": ctx.upstream_model, "stream": stream}

    def extract_text(self, payload: dict[str, Any]) -> str | None:
        if isinstance(payload.get("output_text"), str):
            return payload["output_text"]
        for output in payload.get("output") or []:
            for item in output.get("content") or []:
                if item.get("type") in {"output_text", "text"} and isinstance(item.get("text"), str):
                    return item["text"]
        return None

    def make_stream_parser(self, ctx: AdapterContext, include_usage: bool) -> StreamParser:
        def text_of(payload: dict[str, Any]) -> str:
            if payload.get("type") == "response.output_text.delta":
                delta = payload.get("delta")
                return delta if isinstance(delta, str) else ""
            return ""

        return OpenAIStreamParser(text_of)


_ANTHROPIC_VERSION = "2023-06-01"
_ANTHROPIC_DEFAULT_MAX_TOKENS = 4096


def _sse(payload: dict[str, Any]) -> bytes:
    return f"data: {json.dumps(payload, ensure_ascii=False)}\n\n".encode()


def _anthropic_stop_reason(reason: str | None) -> str:
    return {
        "end_turn": "stop",
        "stop_sequence": "stop",
        "max_tokens": "length",
        "tool_use": "tool_calls",
    }.get(reason or "", "stop")


class AnthropicMessagesAdapter(ProviderAdapter):
    """Anthropic Messages 协议适配器：双向转换请求体、响应体与 SSE 事件。"""

    protocol = "anthropic"

    def endpoint(self, ctx: AdapterContext) -> str:
        return "/v1/messages"

    def stream_accept(self) -> str:
        return "text/event-stream"

    def headers(self, provider: ProviderConfig, ctx: AdapterContext) -> dict[str, str]:
        headers = {
            "Content-Type": "application/json",
            "anthropic-version": _ANTHROPIC_VERSION,
            **provider.extra_headers,
        }
        key = provider.api_key.get_secret_value()
        if key:
            headers["x-api-key"] = key
        return headers

    def build_body(self, ctx: AdapterContext, body: dict[str, Any], stream: bool) -> dict[str, Any]:
        system_parts, messages = self._convert_messages(ctx.client_api, body)
        schema = schema_from_client_body(ctx.client_api, body)
        if schema is not None:
            system_parts.append(
                "Respond with a single JSON value that validates against this JSON Schema, "
                f"with no Markdown fences and no extra prose:\n{json.dumps(schema, ensure_ascii=False)}"
            )
        payload: dict[str, Any] = {
            "model": ctx.upstream_model,
            "messages": messages or [{"role": "user", "content": " "}],
            "max_tokens": self._max_tokens(body),
            "stream": stream,
        }
        if system_parts:
            payload["system"] = "\n\n".join(system_parts)
        for key in ("temperature", "top_p"):
            if body.get(key) is not None:
                payload[key] = body[key]
        return payload

    @staticmethod
    def _max_tokens(body: dict[str, Any]) -> int:
        for key in ("max_tokens", "max_completion_tokens", "max_output_tokens"):
            value = body.get(key)
            if isinstance(value, int) and value > 0:
                return value
        return _ANTHROPIC_DEFAULT_MAX_TOKENS

    def _convert_messages(
        self, client_api: str, body: dict[str, Any]
    ) -> tuple[list[str], list[dict[str, Any]]]:
        system_parts: list[str] = []
        messages: list[dict[str, Any]] = []
        if client_api == "chat":
            raw_messages = body.get("messages") or []
        else:
            instructions = body.get("instructions")
            if instructions:
                system_parts.append(_content_text(instructions))
            source = body.get("input")
            if isinstance(source, str):
                raw_messages = [{"role": "user", "content": source}]
            elif isinstance(source, list):
                raw_messages = source
            else:
                raw_messages = []
        for message in raw_messages:
            if not isinstance(message, dict):
                continue
            role = message.get("role")
            text = _content_text(message.get("content"))
            if role in ("system", "developer"):
                if text:
                    system_parts.append(text)
                continue
            if not text:
                continue
            messages.append({"role": "assistant" if role == "assistant" else "user", "content": text})
        return system_parts, messages

    def usage_from_payload(self, payload: dict[str, Any]) -> tuple[int, int, int]:
        usage = payload.get("usage") or {}
        input_tokens = int(usage.get("input_tokens") or 0)
        output_tokens = int(usage.get("output_tokens") or 0)
        cached_tokens = int(usage.get("cache_read_input_tokens") or 0)
        return input_tokens, output_tokens, cached_tokens

    def extract_text(self, payload: dict[str, Any]) -> str | None:
        blocks = payload.get("content")
        if not isinstance(blocks, list):
            return None
        texts = [
            block["text"]
            for block in blocks
            if isinstance(block, dict) and block.get("type") == "text" and isinstance(block.get("text"), str)
        ]
        return "".join(texts) if texts else None

    def to_client_response(self, ctx: AdapterContext, payload: dict[str, Any]) -> dict[str, Any]:
        text = self.text_from_response(payload)
        input_tokens, output_tokens, cached_tokens = self.usage_from_payload(payload)
        response_id = payload.get("id") or f"msg_{ctx.request_id}"
        stop_reason = _anthropic_stop_reason(payload.get("stop_reason"))
        if ctx.client_api == "chat":
            return {
                "id": response_id,
                "object": "chat.completion",
                "created": ctx.created,
                "model": ctx.requested_model,
                "choices": [
                    {
                        "index": 0,
                        "message": {"role": "assistant", "content": text},
                        "finish_reason": stop_reason,
                    }
                ],
                "usage": {
                    "prompt_tokens": input_tokens,
                    "completion_tokens": output_tokens,
                    "total_tokens": input_tokens + output_tokens,
                    "prompt_tokens_details": {"cached_tokens": cached_tokens},
                },
            }
        return {
            "id": response_id,
            "object": "response",
            "created_at": ctx.created,
            "model": ctx.requested_model,
            "status": "completed",
            "output_text": text,
            "output": [
                {
                    "type": "message",
                    "role": "assistant",
                    "content": [{"type": "output_text", "text": text}],
                }
            ],
            "usage": {
                "input_tokens": input_tokens,
                "output_tokens": output_tokens,
                "total_tokens": input_tokens + output_tokens,
                "input_tokens_details": {"cached_tokens": cached_tokens},
            },
        }

    def make_stream_parser(self, ctx: AdapterContext, include_usage: bool) -> StreamParser:
        return AnthropicStreamParser(self, ctx, include_usage)

    def chunk_bytes(
        self, ctx: AdapterContext, delta: dict[str, Any], finish_reason: str | None
    ) -> bytes:
        if ctx.client_api == "chat":
            return _sse(
                {
                    "id": ctx.request_id,
                    "object": "chat.completion.chunk",
                    "created": ctx.created,
                    "model": ctx.requested_model,
                    "choices": [{"index": 0, "delta": delta, "finish_reason": finish_reason}],
                }
            )
        if "content" in delta:
            return _sse(
                {
                    "type": "response.output_text.delta",
                    "response_id": ctx.request_id,
                    "output_index": 0,
                    "content_index": 0,
                    "delta": delta["content"],
                }
            )
        return _sse(
            {
                "type": "response.output_item.added",
                "response_id": ctx.request_id,
                "output_index": 0,
                "item": {"type": "message", "role": "assistant", "content": []},
            }
        )

    def usage_bytes(self, ctx: AdapterContext, usage: tuple[int, int, int]) -> bytes:
        input_tokens, output_tokens, cached_tokens = usage
        if ctx.client_api == "chat":
            return _sse(
                {
                    "id": ctx.request_id,
                    "object": "chat.completion.chunk",
                    "created": ctx.created,
                    "model": ctx.requested_model,
                    "choices": [],
                    "usage": {
                        "prompt_tokens": input_tokens,
                        "completion_tokens": output_tokens,
                        "total_tokens": input_tokens + output_tokens,
                        "prompt_tokens_details": {"cached_tokens": cached_tokens},
                    },
                }
            )
        return _sse(
            {
                "type": "response.completed",
                "response": {
                    "id": ctx.request_id,
                    "object": "response",
                    "created_at": ctx.created,
                    "model": ctx.requested_model,
                    "status": "completed",
                    "usage": {
                        "input_tokens": input_tokens,
                        "output_tokens": output_tokens,
                        "total_tokens": input_tokens + output_tokens,
                        "input_tokens_details": {"cached_tokens": cached_tokens},
                    },
                },
            }
        )


class AnthropicStreamParser(StreamParser):
    """把 Anthropic SSE 事件翻译成 OpenAI Chat/Responses 风格的 SSE。"""

    def __init__(self, adapter: AnthropicMessagesAdapter, ctx: AdapterContext, include_usage: bool) -> None:
        self.adapter = adapter
        self.ctx = ctx
        self.include_usage = include_usage
        self.decoder = SSEDecoder()
        self.usage: tuple[int, int, int] = (0, 0, 0)
        self.started = False

    def feed(self, chunk: bytes) -> list[StreamPiece]:
        pieces: list[StreamPiece] = []
        text_parts: list[str] = []
        for event, data in self.decoder.feed(chunk):
            if not data:
                continue
            try:
                payload = json.loads(data)
            except json.JSONDecodeError:
                continue
            event_type = payload.get("type") or event
            if event_type == "message_start":
                usage = (payload.get("message") or {}).get("usage") or {}
                self.usage = (
                    int(usage.get("input_tokens") or 0),
                    int(usage.get("output_tokens") or 0),
                    int(usage.get("cache_read_input_tokens") or 0),
                )
                if not self.started:
                    self.started = True
                    pieces.append(
                        StreamPiece(output=self.adapter.chunk_bytes(self.ctx, {"role": "assistant"}, None))
                    )
            elif event_type == "content_block_delta":
                delta = payload.get("delta") or {}
                if delta.get("type") == "text_delta":
                    text = delta.get("text") or ""
                    if text:
                        text_parts.append(text)
                        pieces.append(
                            StreamPiece(output=self.adapter.chunk_bytes(self.ctx, {"content": text}, None))
                        )
            elif event_type == "message_delta":
                usage = payload.get("usage") or {}
                output_tokens = int(usage.get("output_tokens") or 0)
                if output_tokens:
                    self.usage = (self.usage[0], output_tokens, self.usage[2])
                stop_reason = _anthropic_stop_reason((payload.get("delta") or {}).get("stop_reason"))
                pieces.append(StreamPiece(output=self.adapter.chunk_bytes(self.ctx, {}, stop_reason)))
            elif event_type == "message_stop":
                if self.include_usage:
                    pieces.append(StreamPiece(output=self.adapter.usage_bytes(self.ctx, self.usage)))
                pieces.append(StreamPiece(output=b"data: [DONE]\n\n"))
            elif event_type == "error":
                error = payload.get("error") or {}
                message = error.get("message") or "Anthropic stream error"
                raise GatewayError(message, status_code=502, error_type="upstream_error", code="stream_error")
        if pieces:
            pieces[-1].usage = self.usage
        return pieces


_OPENAI_CHAT = OpenAIChatAdapter()
_OPENAI_RESPONSES = OpenAIResponsesAdapter()
_ANTHROPIC = AnthropicMessagesAdapter()


def supports_client_api(route_api: str, client_api: str) -> bool:
    """判断某条路由协议能否服务客户端入口协议。"""

    if route_api == "both":
        return True
    if route_api == "anthropic":
        return client_api in CLIENT_APIS
    return route_api == client_api


def adapter_for(route_api: str, client_api: str) -> ProviderAdapter:
    """根据路由声明的上游协议 + 客户端入口协议选出适配器。"""

    if route_api == "anthropic":
        return _ANTHROPIC
    if route_api == "responses":
        return _OPENAI_RESPONSES
    return _OPENAI_CHAT if client_api == "chat" else _OPENAI_RESPONSES


def schema_from_client_body(client_api: str, body: dict[str, Any]) -> dict[str, Any] | None:
    """从客户端请求体提取结构化输出 Schema（与上游协议无关）。"""

    if client_api == "chat":
        response_format = body.get("response_format") or {}
        if response_format.get("type") != "json_schema":
            return None
        return (response_format.get("json_schema") or {}).get("schema")
    text_format = (body.get("text") or {}).get("format") or {}
    if text_format.get("type") != "json_schema":
        return None
    return text_format.get("schema")


def inject_prompt(
    client_api: str, body: dict[str, Any], role: str, content: str, position: str
) -> dict[str, Any]:
    """把渲染后的 Prompt 注入客户端协议请求体。"""

    injected = dict(body)
    if client_api == "chat":
        message = {"role": role, "content": content}
        messages = list(body.get("messages", []))
        if position == "append":
            messages.append(message)
        else:
            messages.insert(0, message)
        injected["messages"] = messages
    else:
        existing = body.get("instructions")
        injected["instructions"] = f"{content}\n\n{existing}" if existing else content
    return injected


def repair_body(client_api: str, body: dict[str, Any], previous: str, instruction: str) -> dict[str, Any]:
    """结构化输出校验失败后，把错误反馈拼进客户端协议请求体。"""

    repaired = dict(body)
    if client_api == "chat":
        repaired["messages"] = [
            *body.get("messages", []),
            {"role": "assistant", "content": previous},
            {"role": "user", "content": instruction},
        ]
    else:
        original = body.get("input", "")
        items = list(original) if isinstance(original, list) else [{"role": "user", "content": original}]
        repaired["input"] = [
            *items,
            {"role": "assistant", "content": previous},
            {"role": "user", "content": instruction},
        ]
    return repaired
