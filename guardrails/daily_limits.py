"""Daily limits for the public demo, so visitors can't use up the API key.

Counts live in Redis when REDIS_URL is set, so they survive a restart. Without
Redis, or if it can't be reached, they are kept in memory.
"""
from __future__ import annotations

import hashlib
import os
import threading
from datetime import datetime, timezone

import redis

TWO_DAYS = 2 * 24 * 3600
WHAT_NEXT = "It starts again at midnight UTC. To carry on now, add your own key in the sidebar."


class DailyLimits:
    def __init__(self, app: str, per_visitor: int, total: int, store=None):
        self.app = app
        self.per_visitor = per_visitor
        self.total = total
        url = os.getenv("REDIS_URL")
        self.store = store or (redis.from_url(url, socket_timeout=3, socket_connect_timeout=3) if url else None)
        self.memory: dict[str, int] = {}
        self.lock = threading.Lock()

    def take(self, visitor: str, cost: int = 1, day: str | None = None) -> str:
        """Use `cost` of today's allowance. Returns "" if allowed, else a message for the visitor."""
        day = day or datetime.now(timezone.utc).date().isoformat()
        mine, everyone = f"{self.app}:{day}:{visitor}", f"{self.app}:{day}:all"
        if self._add(mine, cost) > self.per_visitor:
            self._add(mine, -cost)
            return (f"You've reached your limit of {self.per_visitor} live requests a day on this free demo. "
                    f"{WHAT_NEXT}")
        if self._add(everyone, cost) > self.total:
            self._add(everyone, -cost)
            self._add(mine, -cost)
            return ("This free demo has reached the shared limit for live requests today. "
                    f"{WHAT_NEXT}")
        return ""

    def _add(self, key: str, amount: int) -> int:
        """Add to a counter and return its new value, as one step."""
        if self.store is not None:
            try:
                pipe = self.store.pipeline()
                pipe.incrby(key, amount)
                pipe.expire(key, TWO_DAYS)
                return pipe.execute()[0]
            except redis.RedisError:
                pass  # count in memory instead
        with self.lock:
            self.memory[key] = self.memory.get(key, 0) + amount
            return self.memory[key]


def visitor_id(headers) -> str:
    """A short hash of the visitor's IP address, so the address itself is never stored."""
    address = headers.get("CF-Connecting-IP") or headers.get("X-Forwarded-For", "local").split(",")[0]
    return hashlib.sha256(address.strip().encode()).hexdigest()[:16]


# One message makes about 4 to 7 model calls, and the free model allows 100 calls a day.
LIMITS = DailyLimits("support", per_visitor=5, total=14)
