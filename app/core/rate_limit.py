from __future__ import annotations

import asyncio
import time
from dataclasses import dataclass

from app.config import RateLimitConfig
from app.core.errors import GatewayError


@dataclass
class Bucket:
    tokens: float
    updated_at: float


class InMemoryRateLimiter:
    """Process-local token bucket keyed by model alias.

    每个模型别名独立计数，未配置的模型回落到全局默认额度。
    Use Redis when running multiple replicas.
    """

    def __init__(self, config: RateLimitConfig) -> None:
        self.config = config
        self._buckets: dict[str, Bucket] = {}
        self._lock = asyncio.Lock()

    async def check(self, model: str | None = None) -> None:
        if not self.config.enabled:
            return
        requests_per_minute, burst = self.config.limit_for(model)
        key = f"model:{model}" if model else "global"
        now = time.monotonic()
        refill_per_second = requests_per_minute / 60
        capacity = float(burst)
        async with self._lock:
            bucket = self._buckets.setdefault(key, Bucket(capacity, now))
            bucket.tokens = min(capacity, bucket.tokens + (now - bucket.updated_at) * refill_per_second)
            bucket.updated_at = now
            if bucket.tokens < 1:
                retry_after = max(1, int((1 - bucket.tokens) / refill_per_second) + 1)
                raise GatewayError(
                    f"Rate limit exceeded for model {model!r}. Retry in {retry_after}s",
                    status_code=429,
                    error_type="rate_limit_error",
                    code="rate_limit_exceeded",
                    param="model" if model else None,
                    retry_after=retry_after,
                )
            bucket.tokens -= 1
