"""app/deps.py — 依赖装配：Session -> Repository -> Service。

路由只声明「我要一个 GeneService」，具体怎么拼由这里决定。测试想换数据源，
只需覆盖 `app.db.get_db`（或整个 service 依赖），路由代码一行不动。
"""

from __future__ import annotations

from typing import Annotated

from fastapi import Depends
from sqlalchemy.orm import Session

from app.db import get_db
from example_gene_service import GeneService
from repositories import GeneRepository, PathwaySearchRepository, get_repository
from search_service import SearchService
from utils.cache import MemoryBackend
from viz.large_graph_cache import LargeGraphCache
from viz.stability import LayoutCache

__all__ = [
    "get_gene_service",
    "get_search_service",
    "large_graph_cache",
    "layout_cache",
    "reset_shared_cache",
    "shared_cache",
]


#: 进程级共享缓存。
#: ⚠️ 为什么不能省：`GeneService` 自带的 SimpleTTLCache 是**随实例创建**的，而
#: FastAPI 每个请求都会新建一个 service 实例 —— 各请求各自持有一份空缓存，等于
#: 没缓存。缓存要真的生效，载体必须是进程级的（这里用内存后端；生产换成
#: `utils.cache.RedisBackend` 即可，两者都遵守 `base_service.CacheProtocol`）。
_shared_cache = MemoryBackend()


def shared_cache() -> MemoryBackend:
    """当前进程的共享缓存后端（测试用它断言/清理缓存状态）。"""
    return _shared_cache


#: 进程级布局快照（P1.4）。键是"查询词 + 几何参数"，**不含 `limit`**：含了就
#: 永远只有完全相同的请求才能命中，而"改 limit 后画面别乱跳"正是它的用途。
_layout_cache = LayoutCache(ttl=900.0, max_entries=64)


def layout_cache() -> LayoutCache:
    """当前进程的布局快照缓存（路由与测试共用同一个实例）。"""
    return _layout_cache


#: 进程级大图渲染缓存：社区划分 + 完整结果两级（见 `viz.large_graph_cache`）。
#: 5k 图一次 auto-γ 要跑 5 次全图 Louvain（约 0.55s），而"从展开视图退回社区层"
#: 会把父图原样重发一遍 —— 那是同一次计算。
#:
#: 容量按内存算：划分一条约 60KB（5k 个 int），结果一条约 0.4–0.8MB（含成员 id），
#: 32 + 8 在 5k 图上合计约 9MB；端点上限 20 000 节点时单条约 1.5MB、合计约 17MB。
#: 要再大就该换 Redis，而不是在这台机器上堆内存。
_large_graph_cache = LargeGraphCache(ttl=900.0, max_partitions=32, max_results=8)


def large_graph_cache() -> LargeGraphCache:
    """当前进程的大图渲染缓存（路由与测试共用同一个实例）。"""
    return _large_graph_cache


def reset_shared_cache() -> None:
    """清空**所有**进程级缓存（服务数据缓存 + 布局快照 + 大图渲染）。

    ⚠️ 测试必须每个用例前后各调一次：共享缓存是**跨用例存活**的模块级状态，
    不清就会让上一个用例缓存住的实体泄漏到下一个用例里，出现「单跑绿、全跑红」。
    布局快照同理：上一个用例给 `signaling` 画了 3 个节点，下一个用例拿它当种子
    会得到 `layout_stability="rebuilt"`，断言就飘了。大图缓存更直接：同样的
    5k 图在第二个用例里会直接命中 `cache_status="hit"`，而不是预期的 `"miss"`。
    """
    _shared_cache.clear()
    _layout_cache.clear()
    _large_graph_cache.clear()


def get_gene_service(db: Annotated[Session, Depends(get_db)]) -> GeneService:
    """请求级装配：一个请求一个 Session，一个 GeneService，共享一个缓存后端。

    用 `Annotated[Session, Depends(...)]` 而不是 `db: Session = Depends(...)`：
    后者是「在默认值里调用函数」，ruff 的 B008 会判违规（tests/conftest.py 里
    是靠 per-file-ignore 压掉的，新代码不必再欠这笔债）。
    """
    return GeneService(get_repository(GeneRepository, db), cache=_shared_cache)


def get_search_service(db: Annotated[Session, Depends(get_db)]) -> SearchService:
    """通路检索服务的请求级装配。

    ⚠️ 必须显式传 `cache=_shared_cache`：`SearchService` 的缓存域是
    `"pathway:search:<query>:<limit>:<exact>"`，不跨请求共享就永远不会命中，
    `cache_ttl=120` 只是写在类属性上的摆设。
    """
    return SearchService(PathwaySearchRepository(db), cache=_shared_cache)
