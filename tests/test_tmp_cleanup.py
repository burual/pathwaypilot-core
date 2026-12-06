"""tests/test_tmp_cleanup.py — `.pytest_tmp` 清理工具（`pytest_tmp_cleanup.py`）。

这个工具的存在理由是一次误诊：`assert not self._finalizers` 被当成 fixture 写错，
实际是上一轮的临时目录删不掉。所以这里钉的不是"删得快"，而是三件更硬的事：

* **只读也能删**：只读文件/目录必须被复位，否则 `rmtree` 在 Windows 上直接抛；
* **幂等**：目录不存在算成功 —— 清理代码不该逼调用方先判存在；
* **回收只碰过期的**：正在跑的那一轮（mtime 新）和显式 `keep` 的目录绝不能被删，
  否则又会造出"测试跑到一半目录没了"的新故障。
"""

from __future__ import annotations

import os
import stat
import time
from pathlib import Path

import pytest

from pytest_tmp_cleanup import (
    STALE_SECONDS,
    process_alive,
    relax_permissions,
    runtime_dir,
    sweep_stale,
    wipe_tree,
)


def _make_tree(root: Path, *, readonly: bool = False) -> Path:
    """造一棵 a/b/c.txt + a/d.txt 的树，可选把条目设成只读。"""
    (root / "a" / "b").mkdir(parents=True)
    (root / "a" / "b" / "c.txt").write_text("c", encoding="utf-8")
    (root / "a" / "d.txt").write_text("d", encoding="utf-8")
    if readonly:
        for path in (
            root / "a" / "b" / "c.txt",
            root / "a" / "d.txt",
            root / "a" / "b",
            root / "a",
        ):
            path.chmod(stat.S_IREAD)
    return root


def test_wipe_tree_removes_readonly_tree(tmp_path: Path) -> None:
    # 这是本仓历史上真踩过的形态：只读文件让 rmtree 失败，残留跨天堆积。
    target = _make_tree(tmp_path / "ro", readonly=True)
    assert not os.access(target / "a" / "d.txt", os.W_OK), "前置条件：文件确实是只读的"

    assert wipe_tree(target) is True
    assert not target.exists()


def test_wipe_tree_is_idempotent(tmp_path: Path) -> None:
    target = _make_tree(tmp_path / "plain")

    assert wipe_tree(target) is True
    # 第二次调用时目录已经不在了，必须仍返回 True —— 清理是幂等的。
    assert wipe_tree(target) is True


def test_relax_permissions_clears_readonly_bit(tmp_path: Path) -> None:
    target = _make_tree(tmp_path / "relax", readonly=True)
    victim = target / "a" / "d.txt"
    assert not os.access(victim, os.W_OK)

    touched = relax_permissions(target)

    assert touched > 0
    assert os.access(victim, os.W_OK)
    assert wipe_tree(target) is True


def test_sweep_removes_only_stale_directories(tmp_path: Path) -> None:
    root = tmp_path / "root"
    fresh = root / "run-fresh"
    stale = root / "run-stale"
    for path in (fresh, stale):
        path.mkdir(parents=True)

    now = time.time()
    old = now - STALE_SECONDS - 1
    os.utime(stale, (old, old))

    removed = sweep_stale(root, now=now)

    assert removed == [stale]
    assert fresh.is_dir(), "正在跑的那一轮不能被回收"


def test_sweep_never_removes_kept_directory(tmp_path: Path) -> None:
    # 本轮目录即使 mtime 很旧（长时间不写文件）也必须活着：它可能正被使用。
    root = tmp_path / "root"
    owned = root / "run-own"
    owned.mkdir(parents=True)
    old = time.time() - STALE_SECONDS - 1
    os.utime(owned, (old, old))

    assert sweep_stale(root, keep=owned, now=time.time()) == []
    assert owned.is_dir()


def test_sweep_on_missing_root_is_noop(tmp_path: Path) -> None:
    assert sweep_stale(tmp_path / "not-created") == []


def test_runtime_dir_is_per_process(tmp_path: Path) -> None:
    assert runtime_dir(tmp_path, 4321).name == "run-4321"
    # 不传 pid 时用当前进程，保证两轮并发 pytest 不会落到同一个目录。
    assert runtime_dir(tmp_path).name == f"run-{os.getpid()}"


def test_sweep_reaps_abandoned_owner_immediately(tmp_path: Path) -> None:
    # 「跑完自动清」真正的兜底：收尾那一刻删掉、十几秒后又被重建的目录，
    # 只能靠下一轮启动时按「属主已退出」回收 —— 它可能一点都不旧。
    root = tmp_path / "root"
    fresh_but_dead = root / "run-4000000"
    fresh_and_alive = root / runtime_dir(tmp_path).name
    for path in (fresh_but_dead, fresh_and_alive):
        path.mkdir(parents=True)

    removed = sweep_stale(root, reap_abandoned=True)

    assert removed == [fresh_but_dead]
    assert fresh_and_alive.is_dir(), "属主还活着的目录不能动"


def test_sweep_without_flag_keeps_fresh_dirs(tmp_path: Path) -> None:
    # 默认不开回收：收尾时可能有另一轮 pytest 在并发跑，判活是启动时才做的事。
    root = tmp_path / "root"
    fresh_but_dead = root / "run-4000000"
    fresh_but_dead.mkdir(parents=True)

    assert sweep_stale(root) == []
    assert fresh_but_dead.is_dir()


def test_process_alive_reports_self(tmp_path: Path) -> None:
    del tmp_path
    assert process_alive(os.getpid()) is True
    # 一个几乎不可能存在的 pid：判死。这是回收残留的前提。
    assert process_alive(4_000_000) is False


def test_basetemp_points_into_repo(request: pytest.FixtureRequest) -> None:
    """conftest 接管时，basetemp 应落在仓库内且按 pid 分目录。

    调用方**有权**显式指定（`--basetemp=...` / `PYTEST_ADDOPTS`），那时 conftest 主动
    不接管 —— 本用例校验的是「默认行为」，不能因为别人改了默认就失败。
    """
    owned = getattr(request.config, "_pathway_owned_basetemp", None)
    if owned is None:
        pytest.skip("调用方显式指定了 basetemp，本用例只校验 conftest 的默认值")
    assert Path(owned).parent.name == ".pytest_tmp"
    assert Path(owned).name == f"run-{os.getpid()}"
    assert str(owned) == str(request.config.option.basetemp)
