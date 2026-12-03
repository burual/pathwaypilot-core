"""sources/__init__.py — 外部数据源适配层。

只负责「把外部数据（KEGG / 未来 Reactome、WikiPathways）变成 `schemas.py` 的契约」，
不碰数据库、不碰业务逻辑。落库由 `repositories/topology_repository.py` 完成。
"""

from __future__ import annotations

__all__: list[str] = []
