"""Redis-backed per-RSU LRU cache and online Zipf popularity tracker.

Uses real Redis sorted sets (`ZADD`/`ZSCORE`/`ZREMRANGEBYRANK`) when Redis is
available (Docker Compose mode), with a transparent in-memory LRU fallback for
local single-host verification without Docker.
"""

from __future__ import annotations

from collections import OrderedDict
import time
from typing import Dict, List, Optional


class EdgeCacheStore:
    def __init__(
        self,
        capacities: Dict[int, int],
        num_contents: int = 20,
        redis_url: Optional[str] = None,
    ) -> None:
        self.capacities = dict(capacities)
        self.num_contents = num_contents
        self.redis_url = redis_url
        self._redis = None
        self.backend = "memory-fallback"

        self._mem_caches: Dict[int, OrderedDict[int, bool]] = {
            rsu_id: OrderedDict() for rsu_id in self.capacities
        }
        self._mem_counts: Dict[int, float] = {cid: 1.0 for cid in range(num_contents)}

        if redis_url:
            self._try_connect_redis(redis_url)

    def _try_connect_redis(self, redis_url: str) -> None:
        try:
            import redis  # type: ignore

            client = redis.Redis.from_url(redis_url, decode_responses=True, socket_connect_timeout=1.5)
            client.ping()
            self._redis = client
            self.backend = "redis"
            # Seed baseline content counts if empty
            if not client.exists("iov:content_counts"):
                client.hset("iov:content_counts", mapping={str(c): "1" for c in range(self.num_contents)})
        except Exception:
            self._redis = None
            self.backend = "memory-fallback"

    def _key(self, rsu_id: int) -> str:
        return f"iov:rsu:{rsu_id}:cache"

    def record_content_request(self, content_id: int) -> float:
        """Increment request counter and return normalized popularity score in [0, 1]."""
        if self._redis is not None:
            try:
                new_val = float(self._redis.hincrby("iov:content_counts", str(content_id), 1))
                all_vals = [float(v) for v in self._redis.hvals("iov:content_counts")]
                max_val = max(all_vals) if all_vals else new_val
                return min(1.0, new_val / max(1.0, max_val))
            except Exception:
                pass

        self._mem_counts[content_id] = self._mem_counts.get(content_id, 1.0) + 1.0
        max_val = max(self._mem_counts.values()) if self._mem_counts else 1.0
        return min(1.0, self._mem_counts[content_id] / max(1.0, max_val))

    def get_cache_hits(self, content_id: int, rsu_ids: List[int]) -> List[bool]:
        if self._redis is not None:
            try:
                pipe = self._redis.pipeline()
                for rid in rsu_ids:
                    pipe.zscore(self._key(rid), str(content_id))
                scores = pipe.execute()
                return [s is not None for s in scores]
            except Exception:
                pass

        return [content_id in self._mem_caches[rid] for rid in rsu_ids]

    def touch(self, rsu_id: int, content_id: int) -> None:
        if self._redis is not None:
            try:
                key = self._key(rsu_id)
                if self._redis.zscore(key, str(content_id)) is not None:
                    self._redis.zadd(key, {str(content_id): time.time()})
                return
            except Exception:
                pass

        cache = self._mem_caches[rsu_id]
        if content_id in cache:
            cache.move_to_end(content_id)

    def put(self, rsu_id: int, content_id: int) -> None:
        cap = self.capacities.get(rsu_id, 0)
        if cap <= 0:
            return

        if self._redis is not None:
            try:
                key = self._key(rsu_id)
                self._redis.zadd(key, {str(content_id): time.time()})
                size = int(self._redis.zcard(key))
                if size > cap:
                    # Evict least recently used (lowest timestamp scores)
                    self._redis.zremrangebyrank(key, 0, size - cap - 1)
                return
            except Exception:
                pass

        cache = self._mem_caches[rsu_id]
        if content_id in cache:
            cache.move_to_end(content_id)
            return
        if len(cache) >= cap:
            cache.popitem(last=False)
        cache[content_id] = True

    def get_all_cached_items(self) -> Dict[int, List[int]]:
        result: Dict[int, List[int]] = {}
        if self._redis is not None:
            try:
                for rid in self.capacities:
                    members = self._redis.zrevrange(self._key(rid), 0, -1)
                    result[rid] = [int(m) for m in members]
                return result
            except Exception:
                pass

        for rid, cache in self._mem_caches.items():
            result[rid] = list(reversed(cache.keys()))
        return result

    def reset(self) -> None:
        if self._redis is not None:
            try:
                for rid in self.capacities:
                    self._redis.delete(self._key(rid))
                self._redis.delete("iov:content_counts")
                self._redis.hset("iov:content_counts", mapping={str(c): "1" for c in range(self.num_contents)})
            except Exception:
                pass

        for cache in self._mem_caches.values():
            cache.clear()
        self._mem_counts = {cid: 1.0 for cid in range(self.num_contents)}
