from __future__ import annotations

import json

import httpx
import pytest

from tests.conftest import gateway_client, make_config


@pytest.mark.asyncio
async def test_chat_retries_then_falls_back_and_records_usage(tmp_path, auth_headers):
    calls: list[tuple[str, str]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        calls.append((request.url.host, body["model"]))
        if request.url.host == "primary.test":
            return httpx.Response(429, json={"error": {"message": "busy"}})
        return httpx.Response(
            200,
            json={
                "id": "chatcmpl_1",
                "object": "chat.completion",
                "model": body["model"],
                "choices": [{"index": 0, "message": {"role": "assistant", "content": "hello"}}],
                "usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15},
            },
        )

    config = make_config(tmp_path / "gateway.db")
    async with gateway_client(config, handler) as client:
        response = await client.post(
            "/v1/chat/completions",
            headers=auth_headers,
            json={"model": "smart", "messages": [{"role": "user", "content": "hi"}]},
        )
        assert response.status_code == 200
        assert response.json()["choices"][0]["message"]["content"] == "hello"
        assert response.headers["x-request-id"].startswith("req_")
        assert calls == [
            ("primary.test", "primary-model"),
            ("primary.test", "primary-model"),
            ("fallback.test", "fallback-model"),
        ]

        usage = (await client.get("/admin/usage", headers=auth_headers)).json()["data"][0]
        assert usage["provider"] == "fallback"
        assert usage["input_tokens"] == 10
        assert usage["output_tokens"] == 5
        assert usage["retries"] == 1
        assert usage["fallbacks"] == 1
        assert usage["cost_usd"] == pytest.approx(0.00005)


@pytest.mark.asyncio
async def test_structured_output_is_locally_validated_and_repaired(tmp_path, auth_headers):
    call_count = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal call_count
        call_count += 1
        body = json.loads(request.content)
        content = '{"name": 123}' if call_count == 1 else '{"name": "Ada"}'
        if call_count == 2:
            assert "failed JSON Schema validation" in body["messages"][-1]["content"]
        return httpx.Response(
            200,
            json={
                "id": f"chatcmpl_{call_count}",
                "choices": [{"message": {"role": "assistant", "content": content}}],
                "usage": {"prompt_tokens": 4, "completion_tokens": 2},
            },
        )

    config = make_config(
        tmp_path / "gateway.db",
        models={"smart": {"routes": [{"provider": "primary", "model": "primary-model", "api": "chat"}]}},
    )
    schema = {
        "type": "object",
        "properties": {"name": {"type": "string"}},
        "required": ["name"],
        "additionalProperties": False,
    }
    async with gateway_client(config, handler) as client:
        response = await client.post(
            "/v1/chat/completions",
            headers=auth_headers,
            json={
                "model": "smart",
                "messages": [{"role": "user", "content": "Name"}],
                "response_format": {
                    "type": "json_schema",
                    "json_schema": {"name": "person", "strict": True, "schema": schema},
                },
            },
        )
        assert response.status_code == 200
        assert json.loads(response.json()["choices"][0]["message"]["content"]) == {"name": "Ada"}
        assert call_count == 2


@pytest.mark.asyncio
async def test_prompt_version_render_and_injection(tmp_path, auth_headers):
    upstream_bodies: list[dict] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        upstream_bodies.append(body)
        return httpx.Response(
            200,
            json={
                "id": "chatcmpl_prompt",
                "choices": [{"message": {"role": "assistant", "content": "ok"}}],
                "usage": {},
            },
        )

    config = make_config(tmp_path / "gateway.db")
    async with gateway_client(config, handler) as client:
        created = await client.post(
            "/v1/prompts",
            headers=auth_headers,
            json={
                "id": "reviewer",
                "name": "Reviewer",
                "content": "You review {{ language }} code.",
                "role": "system",
            },
        )
        assert created.status_code == 201
        assert created.json()["version"] == 1

        rendered = await client.post(
            "/v1/prompts/reviewer/render",
            headers=auth_headers,
            json={"variables": {"language": "Python"}},
        )
        assert rendered.json()["content"] == "You review Python code."

        response = await client.post(
            "/v1/chat/completions",
            headers=auth_headers,
            json={
                "model": "smart",
                "messages": [{"role": "user", "content": "Review this"}],
                "gateway_prompt": {"id": "reviewer", "variables": {"language": "Python"}},
            },
        )
        assert response.status_code == 200
        assert upstream_bodies[-1]["messages"][0] == {
            "role": "system",
            "content": "You review Python code.",
        }


@pytest.mark.asyncio
async def test_streaming_sse_is_forwarded_and_usage_is_captured(tmp_path, auth_headers):
    def handler(_: httpx.Request) -> httpx.Response:
        sse = (
            'data: {"id":"chatcmpl_s","choices":[{"delta":{"content":"Hi"}}]}\n\n'
            'data: {"id":"chatcmpl_s","choices":[],"usage":{"prompt_tokens":3,"completion_tokens":1}}\n\n'
            "data: [DONE]\n\n"
        )
        return httpx.Response(200, content=sse, headers={"content-type": "text/event-stream"})

    config = make_config(
        tmp_path / "gateway.db",
        stream_checkpoint={"enabled": True, "flush_interval_seconds": 1, "max_chars": 10_000},
    )
    async with gateway_client(config, handler) as client:
        async with client.stream(
            "POST",
            "/v1/chat/completions",
            headers=auth_headers,
            json={"model": "smart", "messages": [{"role": "user", "content": "hi"}], "stream": True},
        ) as response:
            body = (await response.aread()).decode()
        assert response.status_code == 200
        assert '"content":"Hi"' in body
        assert "data: [DONE]" in body

        usage = (await client.get("/admin/usage", headers=auth_headers)).json()["data"][0]
        assert usage["input_tokens"] == 3
        assert usage["output_tokens"] == 1
        assert usage["first_token_ms"] is not None
        checkpoint = (
            await client.get(
                f"/v1/streams/{response.headers['x-request-id']}/checkpoint", headers=auth_headers
            )
        ).json()
        assert checkpoint["status"] == "success"
        assert checkpoint["content"] == "Hi"


@pytest.mark.asyncio
async def test_responses_api_and_auth_error(tmp_path, auth_headers):
    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.path == "/v1/responses"
        body = json.loads(request.content)
        assert body["model"] == "primary-model"
        return httpx.Response(
            200,
            json={
                "id": "resp_1",
                "object": "response",
                "output_text": "done",
                "output": [],
                "usage": {"input_tokens": 2, "output_tokens": 1},
            },
        )

    config = make_config(tmp_path / "gateway.db")
    async with gateway_client(config, handler) as client:
        unauthorized = await client.get("/v1/models")
        assert unauthorized.status_code == 401
        assert unauthorized.json()["error"]["type"] == "authentication_error"

        response = await client.post(
            "/v1/responses",
            headers=auth_headers,
            json={"model": "smart", "input": "hello"},
        )
        assert response.status_code == 200
        assert response.json()["output_text"] == "done"


@pytest.mark.asyncio
async def test_gateway_rate_limit_uses_openai_error_shape(tmp_path, auth_headers):
    def handler(_: httpx.Request) -> httpx.Response:
        raise AssertionError("Model listing must not call an upstream provider")

    config = make_config(
        tmp_path / "gateway.db",
        rate_limit={"enabled": True, "requests_per_minute": 1, "burst": 1},
    )
    async with gateway_client(config, handler) as client:
        first = await client.get("/v1/models", headers=auth_headers)
        second = await client.get("/v1/models", headers=auth_headers)
        assert first.status_code == 200
        assert second.status_code == 429
        assert second.json()["error"]["type"] == "rate_limit_error"
        assert second.json()["error"]["code"] == "rate_limit_exceeded"


@pytest.mark.asyncio
async def test_rate_limit_is_per_model(tmp_path, auth_headers):
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "id": "chatcmpl_rl",
                "choices": [{"message": {"role": "assistant", "content": "ok"}}],
                "usage": {},
            },
        )

    config = make_config(
        tmp_path / "gateway.db",
        rate_limit={
            "enabled": True,
            "requests_per_minute": 100,
            "burst": 100,
            "per_model": {"smart": {"requests_per_minute": 1, "burst": 1}},
        },
        models={
            "smart": {"routes": [{"provider": "primary", "model": "primary-model", "api": "chat"}]},
            "other": {"routes": [{"provider": "primary", "model": "primary-model", "api": "chat"}]},
        },
    )
    async with gateway_client(config, handler) as client:
        payload = {"messages": [{"role": "user", "content": "hi"}]}
        smart = {"model": "smart", **payload}
        first = await client.post("/v1/chat/completions", headers=auth_headers, json=smart)
        second = await client.post("/v1/chat/completions", headers=auth_headers, json=smart)
        other = await client.post(
            "/v1/chat/completions", headers=auth_headers, json={"model": "other", **payload}
        )
        assert first.status_code == 200
        assert second.status_code == 429
        assert second.json()["error"]["param"] == "model"
        assert second.headers["retry-after"]
        assert other.status_code == 200


@pytest.mark.asyncio
async def test_anthropic_route_translates_request_and_response(tmp_path, auth_headers):
    captured: dict = {}

    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.path == "/v1/messages"
        captured["headers"] = request.headers
        captured["body"] = json.loads(request.content)
        return httpx.Response(
            200,
            json={
                "id": "msg_1",
                "type": "message",
                "role": "assistant",
                "content": [{"type": "text", "text": "你好"}],
                "stop_reason": "end_turn",
                "usage": {"input_tokens": 7, "output_tokens": 3, "cache_read_input_tokens": 2},
            },
        )

    config = make_config(
        tmp_path / "gateway.db",
        providers={
            "primary": {"base_url": "https://primary.test", "api_key": "upstream-a"},
            "claude": {"base_url": "https://claude.test", "api_key": "sk-ant"},
        },
        models={
            "flash": {"routes": [{"provider": "claude", "model": "flash-model", "api": "anthropic"}]}
        },
        pricing={"flash-model": {"input_per_million": 1, "output_per_million": 2}},
    )
    async with gateway_client(config, handler) as client:
        response = await client.post(
            "/v1/chat/completions",
            headers=auth_headers,
            json={
                "model": "flash",
                "messages": [
                    {"role": "system", "content": "Be terse."},
                    {"role": "user", "content": "hi"},
                ],
                "max_completion_tokens": 128,
            },
        )
        assert response.status_code == 200
        body = response.json()
        assert body["object"] == "chat.completion"
        assert body["choices"][0]["message"]["content"] == "你好"
        assert body["choices"][0]["finish_reason"] == "stop"
        assert body["usage"]["prompt_tokens"] == 7
        assert captured["headers"]["x-api-key"] == "sk-ant"
        assert captured["headers"]["anthropic-version"]
        upstream_body = captured["body"]
        assert upstream_body["system"] == "Be terse."
        assert upstream_body["max_tokens"] == 128
        assert upstream_body["messages"] == [{"role": "user", "content": "hi"}]

        usage = (await client.get("/admin/usage", headers=auth_headers)).json()["data"][0]
        assert usage["upstream_model"] == "flash-model"
        assert usage["input_tokens"] == 7
        assert usage["output_tokens"] == 3
        assert usage["cached_tokens"] == 2

        responses_result = await client.post(
            "/v1/responses",
            headers=auth_headers,
            json={"model": "flash", "input": "hi", "instructions": "Be terse."},
        )
        assert responses_result.status_code == 200
        assert responses_result.json()["output_text"] == "你好"
        assert captured["body"]["system"] == "Be terse."
        assert captured["body"]["messages"] == [{"role": "user", "content": "hi"}]


@pytest.mark.asyncio
async def test_anthropic_stream_is_translated_to_openai_chunks(tmp_path, auth_headers):
    def handler(_: httpx.Request) -> httpx.Response:
        sse = (
            'event: message_start\ndata: {"type":"message_start","message":{"id":"msg_1",'
            '"usage":{"input_tokens":5,"output_tokens":1}}}\n\n'
            'event: content_block_delta\ndata: {"type":"content_block_delta",'
            '"delta":{"type":"text_delta","text":"Hi"}}\n\n'
            'event: message_delta\ndata: {"type":"message_delta","delta":{"stop_reason":"end_turn"},'
            '"usage":{"output_tokens":2}}\n\n'
            'event: message_stop\ndata: {"type":"message_stop"}\n\n'
        )
        return httpx.Response(200, content=sse, headers={"content-type": "text/event-stream"})

    config = make_config(
        tmp_path / "gateway.db",
        providers={
            "primary": {"base_url": "https://primary.test", "api_key": "upstream-a"},
            "claude": {"base_url": "https://claude.test", "api_key": "sk-ant"},
        },
        models={
            "flash": {"routes": [{"provider": "claude", "model": "flash-model", "api": "anthropic"}]}
        },
    )
    async with gateway_client(config, handler) as client:
        async with client.stream(
            "POST",
            "/v1/chat/completions",
            headers=auth_headers,
            json={
                "model": "flash",
                "messages": [{"role": "user", "content": "hi"}],
                "stream": True,
                "stream_options": {"include_usage": True},
            },
        ) as response:
            raw = (await response.aread()).decode()
        assert response.status_code == 200
        events = [
            json.loads(line[5:])
            for line in raw.splitlines()
            if line.startswith("data:") and line[5:].strip() not in ("", "[DONE]")
        ]
        assert any(
            event.get("choices") and event["choices"][0]["delta"].get("content") == "Hi" for event in events
        )
        assert any(
            event.get("choices") and event["choices"][0].get("finish_reason") == "stop"
            for event in events
        )
        assert any(event.get("usage", {}).get("completion_tokens") == 2 for event in events)
        assert "data: [DONE]" in raw

        usage = (await client.get("/admin/usage", headers=auth_headers)).json()["data"][0]
        assert usage["input_tokens"] == 5
        assert usage["output_tokens"] == 2
        assert usage["first_token_ms"] is not None

