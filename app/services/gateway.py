from __future__ import annotations

import asyncio
import json
import logging
import random
import time
import uuid
from collections.abc import AsyncIterator
from typing import Any

import httpx
from fastapi import Request

from app.config import GatewayConfig, RouteTarget
from app.core.errors import GatewayError, StructuredOutputError, UpstreamError, error_payload
from app.schemas import PromptReference
from app.services.adapters import (
    AdapterContext,
    ProviderAdapter,
    adapter_for,
    inject_prompt,
    repair_body,
    schema_from_client_body,
)
from app.services.prompts import PromptRepository
from app.services.router import ModelRouter
from app.services.structured import repair_instruction, validate_response
from app.services.upstream import UpstreamClient
from app.services.usage import UsageEvent, UsageRepository

logger = logging.getLogger(__name__)


class GatewayService:
    def __init__(
        self,
        config: GatewayConfig,
        router: ModelRouter,
        upstream: UpstreamClient,
        prompts: PromptRepository,
        usage: UsageRepository,
    ) -> None:
        self.config = config
        self.router = router
        self.upstream = upstream
        self.prompts = prompts
        self.usage = usage

    async def prepare_body(
        self,
        api: str,
        raw_body: dict[str, Any],
        prompt_ref: PromptReference | None,
    ) -> tuple[dict[str, Any], tuple[str | None, int | None]]:
        body = dict(raw_body)
        body.pop("gateway_prompt", None)
        if prompt_ref is None:
            return body, (None, None)
        prompt, rendered = await self.prompts.render(prompt_ref.id, prompt_ref.variables, prompt_ref.version)
        return (
            inject_prompt(api, body, prompt.role, rendered, prompt_ref.position),
            (prompt.id, prompt.version),
        )

    def _context(
        self, api: str, requested_model: str, target: RouteTarget, request_id: str
    ) -> AdapterContext:
        return AdapterContext(
            client_api=api,
            requested_model=requested_model,
            upstream_model=target.model,
            request_id=request_id,
        )

    async def call_json(
        self,
        api: str,
        body: dict[str, Any],
        identity: str,
        prompt_meta: tuple[str | None, int | None],
    ) -> tuple[dict[str, Any], str]:
        request_id = f"req_{uuid.uuid4().hex}"
        started = time.perf_counter()
        requested_model = str(body["model"])
        event = UsageEvent(
            request_id=request_id,
            api_key_hash=identity,
            endpoint=f"/v1/{'chat/completions' if api == 'chat' else 'responses'}",
            requested_model=requested_model,
            prompt_id=prompt_meta[0],
            prompt_version=prompt_meta[1],
        )
        schema = schema_from_client_body(api, body)
        working_body = dict(body)
        last_error: GatewayError | None = None
        structured_attempt = 0
        try:
            while True:
                result: dict[str, Any] | None = None
                selected: RouteTarget | None = None
                adapter: ProviderAdapter | None = None
                ctx: AdapterContext | None = None
                for route_index, target in enumerate(self.router.candidates(requested_model, api)):
                    selected = target
                    adapter = adapter_for(target.api, api)
                    ctx = self._context(api, requested_model, target, request_id)
                    upstream_body = adapter.build_body(ctx, working_body, False)
                    for attempt in range(self.config.retry.max_attempts_per_route):
                        try:
                            result = await self.upstream.request_json(
                                adapter, ctx, target.provider, upstream_body
                            )
                            self.router.record_success(target.provider)
                            input_tokens, output_tokens, cached_tokens = adapter.usage_from_payload(result)
                            event.input_tokens += input_tokens
                            event.output_tokens += output_tokens
                            event.cached_tokens += cached_tokens
                            break
                        except UpstreamError as exc:
                            last_error = exc
                            self.router.record_failure(target.provider)
                            if not exc.retryable or attempt + 1 >= self.config.retry.max_attempts_per_route:
                                break
                            event.retries += 1
                            await self._backoff(attempt)
                    if result is not None:
                        event.fallbacks = route_index
                        break
                if result is None or selected is None or adapter is None or ctx is None:
                    raise last_error or GatewayError("All upstream routes failed", status_code=502)

                event.provider = selected.provider
                event.upstream_model = selected.model
                if schema is None:
                    return adapter.to_client_response(ctx, result), request_id
                try:
                    validate_response(adapter, result, schema)
                    return adapter.to_client_response(ctx, result), request_id
                except StructuredOutputError as exc:
                    if structured_attempt >= self.config.structured_output_retries:
                        raise
                    structured_attempt += 1
                    event.retries += 1
                    working_body = repair_body(
                        api,
                        working_body,
                        adapter.extract_text(result) or "",
                        repair_instruction(exc, schema),
                    )
        except GatewayError as exc:
            event.status = "error"
            event.status_code = exc.status_code
            event.error_type = exc.error_type
            event.error_message = exc.message
            raise
        finally:
            event.latency_ms = round((time.perf_counter() - started) * 1000, 3)
            if event.upstream_model:
                event.cost_usd = self.usage.calculate_cost(
                    event.upstream_model, event.input_tokens, event.output_tokens, event.cached_tokens
                )
            await self._record_usage_safely(event)

    async def stream(
        self,
        api: str,
        body: dict[str, Any],
        identity: str,
        prompt_meta: tuple[str | None, int | None],
        client_request: Request,
    ) -> tuple[AsyncIterator[bytes], str]:
        request_id = f"req_{uuid.uuid4().hex}"
        requested_model = str(body["model"])
        include_usage = api == "responses" or bool((body.get("stream_options") or {}).get("include_usage"))
        event = UsageEvent(
            request_id=request_id,
            api_key_hash=identity,
            endpoint=f"/v1/{'chat/completions' if api == 'chat' else 'responses'}",
            requested_model=requested_model,
            stream=True,
            prompt_id=prompt_meta[0],
            prompt_version=prompt_meta[1],
        )

        async def generate() -> AsyncIterator[bytes]:
            started = time.perf_counter()
            emitted = False
            completed = False
            last_error: GatewayError | None = None
            checkpoint_content = ""
            last_checkpoint_flush = started
            try:
                candidates = self.router.candidates(requested_model, api)
                for route_index, target in enumerate(candidates):
                    adapter = adapter_for(target.api, api)
                    ctx = self._context(api, requested_model, target, request_id)
                    upstream_body = adapter.build_body(ctx, body, True)
                    for attempt in range(self.config.retry.max_attempts_per_route):
                        opened = None
                        parser = adapter.make_stream_parser(ctx, include_usage)
                        try:
                            opened = await self.upstream.open_stream(
                                adapter, ctx, target.provider, upstream_body
                            )
                            event.provider = target.provider
                            event.upstream_model = target.model
                            event.fallbacks = route_index
                            async for chunk in opened.response.aiter_bytes():
                                if await client_request.is_disconnected():
                                    event.status = "cancelled"
                                    event.status_code = 499
                                    return
                                for piece in parser.feed(chunk):
                                    if piece.usage is not None:
                                        (
                                            event.input_tokens,
                                            event.output_tokens,
                                            event.cached_tokens,
                                        ) = piece.usage
                                    if piece.text:
                                        checkpoint_content = (checkpoint_content + piece.text)[
                                            -self.config.stream_checkpoint.max_chars :
                                        ]
                                    if piece.output:
                                        if not emitted:
                                            emitted = True
                                            event.first_token_ms = round(
                                                (time.perf_counter() - started) * 1000, 3
                                            )
                                        yield piece.output
                                if self.config.stream_checkpoint.enabled and checkpoint_content:
                                    now = time.perf_counter()
                                    if (
                                        now - last_checkpoint_flush
                                        >= self.config.stream_checkpoint.flush_interval_seconds
                                    ):
                                        await self._save_checkpoint_safely(
                                            request_id,
                                            api,
                                            requested_model,
                                            "streaming",
                                            checkpoint_content,
                                        )
                                        last_checkpoint_flush = now
                            self.router.record_success(target.provider)
                            completed = True
                            return
                        except (UpstreamError, httpx.HTTPError) as exc:
                            if isinstance(exc, UpstreamError):
                                upstream_error = exc
                            else:
                                upstream_error = UpstreamError(
                                    f"{target.provider}: stream interrupted: {type(exc).__name__}",
                                    retryable=not emitted,
                                )
                            last_error = upstream_error
                            self.router.record_failure(target.provider)
                            if emitted:
                                event.status = "error"
                                event.status_code = 502
                                event.error_type = "stream_error"
                                event.error_message = upstream_error.message
                                yield self._sse_error(upstream_error)
                                yield b"data: [DONE]\n\n"
                                return
                            if (
                                not upstream_error.retryable
                                or attempt + 1 >= self.config.retry.max_attempts_per_route
                            ):
                                break
                            event.retries += 1
                            await self._backoff(attempt)
                        finally:
                            if opened is not None:
                                await opened.response.aclose()
                error = last_error or GatewayError("All upstream routes failed", status_code=502)
                event.status = "error"
                event.status_code = error.status_code
                event.error_type = error.error_type
                event.error_message = error.message
                yield self._sse_error(error)
                yield b"data: [DONE]\n\n"
            except asyncio.CancelledError:
                event.status = "cancelled"
                event.status_code = 499
                raise
            except GatewayError as exc:
                event.status = "error"
                event.status_code = exc.status_code
                event.error_type = exc.error_type
                event.error_message = exc.message
                yield self._sse_error(exc)
                yield b"data: [DONE]\n\n"
            finally:
                if completed:
                    event.status = "success"
                    event.status_code = 200
                event.latency_ms = round((time.perf_counter() - started) * 1000, 3)
                if event.upstream_model:
                    event.cost_usd = self.usage.calculate_cost(
                        event.upstream_model, event.input_tokens, event.output_tokens, event.cached_tokens
                    )
                if self.config.stream_checkpoint.enabled:
                    await self._save_checkpoint_safely(
                        request_id,
                        api,
                        requested_model,
                        event.status,
                        checkpoint_content,
                    )
                await self._record_usage_safely(event)

        return generate(), request_id

    async def _backoff(self, attempt: int) -> None:
        base = self.config.retry.base_delay_seconds * (2**attempt)
        delay = min(base, self.config.retry.max_delay_seconds)
        await asyncio.sleep(delay * random.uniform(0.75, 1.25))

    async def _record_usage_safely(self, event: UsageEvent) -> None:
        try:
            await self.usage.record(event)
        except Exception:
            logger.exception("Failed to persist usage event %s", event.request_id)

    async def _save_checkpoint_safely(
        self,
        request_id: str,
        api: str,
        model: str,
        status: str,
        content: str,
    ) -> None:
        try:
            await self.usage.save_checkpoint(request_id, api, model, status, content)
        except Exception:
            logger.exception("Failed to persist stream checkpoint %s", request_id)

    @staticmethod
    def _sse_error(error: GatewayError) -> bytes:
        return f"data: {json.dumps(error_payload(error), ensure_ascii=False)}\n\n".encode()
