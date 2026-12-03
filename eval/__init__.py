"""检索评测工件（标注集 / 池子生成 / 指标）。

做成包而不是散脚本，是为了让 `python -m eval.build_pool` 能正确解析顶层
`app` / `repositories` 的导入（直接 `python eval/build_pool.py` 时
`sys.path[0]` 是 eval/ 目录，仓库根不在搜索路径里）。
"""
