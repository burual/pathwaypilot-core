"""装配层：`PATHWAYPILOT_REDIS_URL` 怎么选后端，以及选不成时怎么降级。

这里不碰真 Redis：`redis` 模块是可选依赖，用 `sys.modules` 注入假模块即可覆盖
三种分支（未安装 / 连不上 / 连上）。
"""

from __future__ import annotations

import sys
import types
from typing import Any

import pytest

from app import deps
from viz.large_graph_cache import LargeGraphCache


class _HealthyRedis:
    """够 `_build_large_graph_cache` 通过的最小实现（只调 ping）。"""

    def ping(self) -> bool:
        return True


@pytest.fixture()
def no_redis_url(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("PATHWAYPILOT_REDIS_URL", raising=False)


def test_defaults_to_local_when_url_absent(no_redis_url: None) -> None:
    assert deps._build_large_graph_cache().stats()["backend"] == "local"


def test_falls_back_when_client_missing(
    monkeypatch: pytest.MonkeyPatch, no_redis_url: None
) -> None:
    """配了 URL 但没装客户端：降级 + 不抛。启动路径上不能因为缓存起不来。"""
    monkeypatch.setenv("PATHWAYPILOT_REDIS_URL", "redis://127.0.0.1:6379/0")
    monkeypatch.setitem(sys.modules, "redis", None)  # 让 `import redis` 抛 ImportError

    assert deps._build_large_graph_cache().stats()["backend"] == "local"


def test_falls_back_when_server_unreachable(
    monkeypatch: pytest.MonkeyPatch, no_redis_url: None
) -> None:
    monkeypatch.setenv("PATHWAYPILOT_REDIS_URL", "redis://127.0.0.1:6379/0")

    module = types.ModuleType("redis")

    class UnreachableRedis:
        @classmethod
        def from_url(cls, url: str, **kwargs: Any) -> UnreachableRedis:
            return cls()

        def ping(self) -> bool:
            raise ConnectionError("connection refused")

    module.Redis = UnreachableRedis  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "redis", module)

    assert deps._build_large_graph_cache().stats()["backend"] == "local"


def test_uses_redis_when_healthy(monkeypatch: pytest.MonkeyPatch, no_redis_url: None) -> None:
    monkeypatch.setenv("PATHWAYPILOT_REDIS_URL", "redis://127.0.0.1:6379/0")

    module = types.ModuleType("redis")

    class HealthyRedis(_HealthyRedis):
        @classmethod
        def from_url(cls, url: str, **kwargs: Any) -> HealthyRedis:
            return cls()

    module.Redis = HealthyRedis  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "redis", module)

    cache = deps._build_large_graph_cache()
    assert cache.stats()["backend"] == "redis"


def test_set_large_graph_cache_swaps_instance(no_redis_url: None) -> None:
    """测试要能替换后端，否则每个用例都会去碰真的共享存储。"""
    original = deps.large_graph_cache()
    try:
        deps.set_large_graph_cache(LargeGraphCache())
        assert deps.large_graph_cache() is not original
    finally:
        deps.set_large_graph_cache(original)
    assert deps.large_graph_cache() is original


def test_reset_clears_the_swapped_cache(no_redis_url: None) -> None:
    """`reset_shared_cache()` 必须清到大图缓存，否则跨用例泄漏成"单跑绿、全跑红"。"""
    original = deps.large_graph_cache()
    replacement = LargeGraphCache()
    try:
        deps.set_large_graph_cache(replacement)
        replacement.put_result(("k",), ({"v": 1}, []))
        deps.reset_shared_cache()
        assert replacement.stats()["result_entries"] == 0
    finally:
        deps.set_large_graph_cache(original)
