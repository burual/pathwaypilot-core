"""retrieval/ — 检索侧的纯算法层（零 IO、零外部依赖）。

与 `viz/` 对称：`viz/` 把「图怎么画」从渲染框架里抽出来，这里把「查询怎么改写、
多路结果怎么合并」从数据库和 Web 框架里抽出来。这样可以单独用 pytest 验证，
也能被仓储、服务、评测脚本三方复用而不需要启动应用。

边界约定：
- 本包**不 import** `app` / `repositories` / `db_models` / `schemas`；
- 词表是静态资源，不来自评测集（尤其不读 `eval/queries.jsonl` 的 `probe` 字段，
  那是标注辅助，拿它当检索输入等于作弊）。
"""

from retrieval.fusion import DEFAULT_RRF_K, expand_with_variants, rrf_fuse
from retrieval.lexicon import (
    ALIASES,
    FUNCTIONAL_PHRASES,
    ZH_TERMS,
    correct_typos,
    expand_functional,
    expand_query,
    is_gene_symbol,
    to_english_terms,
)

__all__ = [
    "ALIASES",
    "DEFAULT_RRF_K",
    "FUNCTIONAL_PHRASES",
    "ZH_TERMS",
    "correct_typos",
    "expand_functional",
    "expand_query",
    "expand_with_variants",
    "is_gene_symbol",
    "rrf_fuse",
    "to_english_terms",
]
