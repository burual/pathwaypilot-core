"""pytest_tmp_cleanup.py — `.pytest_tmp` 的权限复位、重试删除与过期回收。

## 为什么单独一个模块，而不是在 conftest 里写三行 `shutil.rmtree`

`--basetemp` 目录删不掉在本仓是**复发型故障**，而且症状会骗人：

* 2026-12-04：33 条用例同时红在 `assert not self._finalizers`，看着像 fixture 生命
  周期写错了，实际是上一轮留下的 `.pytest_tmp*` 被占用，`rm_rf` 只删了一半；
* 2026-12-05：pytest 收尾清理系统临时目录时被环境的安全阀中断，hook 报 exit 1，
  而用例其实全绿。

两次都不是测试代码的问题。结论：清理必须**自带权限复位与重试**，不能指望
`shutil.rmtree` 一次成功。

## Windows 上「删不掉」具体是哪几件事

1. **只读属性**：测试里写出的文件若被 `chmod` 成只读，`rmtree` 直接 PermissionError；
2. **ACL**：pytest 用 `mkdir(mode=0o700)` 建 basetemp。POSIX 上这是权限位，Windows
   上 `mode` 被忽略、ACL 继承自父目录 —— 但父目录一旦被历史操作收紧过，继承下来的
   子项就缺「删除」权限，只有 `icacls /reset` 能把它复位成「继承」；
3. **句柄未释放**（最常见）：上一轮的子进程没退干净，或者杀软正在扫。这种只能靠
   重试熬过去。

所以 `wipe_tree` 的顺序是「先直接删，失败才复位权限，再重试」：正常路径不付代价，
异常路径才动 ACL（`icacls` 是进程调用，比 `rmtree` 贵两个数量级）。重试 4 次仍失败
就**放弃并返回 False** —— 说明确实有活进程占着，此时应当保留目录并让人看见，
而不是静默重试到天荒地老。

## 与 conftest 的分工

本模块只管「怎么删干净」，不含任何 pytest 钩子；生命周期（谁在什么时候调）在
`tests/conftest.py` 第 6 节。这样这个文件可以脱离 pytest 单独测。
"""

from __future__ import annotations

import os
import shutil
import stat
import subprocess
import time
from pathlib import Path

__all__ = [
    "STALE_SECONDS",
    "TMP_DIRNAME",
    "relax_permissions",
    "runtime_dir",
    "sweep_stale",
    "wipe_tree",
]

#: 仓库内的临时根。与 `.gitignore` / `pyproject.toml` 里的排除项保持一致。
TMP_DIRNAME = ".pytest_tmp"

#: 过期多久的残留目录可以被回收。取 6 小时：足够覆盖「失败后想翻一下临时文件」的
#: 时间窗，又不至于让残留跨天堆积。这个值只用于「属主进程还活着」的目录 ——
#: 属主已经退出的残留由 `reap_abandoned` 立刻收掉，见 `sweep_stale`。
STALE_SECONDS = 6 * 3600

#: 单次 `wipe_tree` 的尝试次数（含首次）。配合下面的指数退避，最坏总等待
#: ≈ 0.2 + 0.4 + 0.8 = 1.4s。实测 `pytest_sessionfinish` 那一刻常被两件事占着：
#: 刚写完的几百 KB 临时文件正被杀软扫描，以及个别 fixture 的句柄还没被回收。
#: 固定短间隔重试基本必然失败一次，必须让等待时间放长。
_WIPE_ATTEMPTS = 4


def _reset_acl(root: Path) -> bool:
    """把 ACL 复位成「继承自父目录」。仅 Windows 有效，其它平台直接返回 False。

    用 `icacls` 而不是 `pywin32`：本仓不引入新依赖，而 `icacls` 是系统自带。
    `/T` 递归、`/C` 单点失败继续、`/Q` 静默 —— 只要它没把权限改坏就算成功，
    失败也不影响后续的只读位清理。
    """
    if os.name != "nt":
        return False
    try:
        completed = subprocess.run(
            ["icacls", str(root), "/reset", "/T", "/C", "/Q"],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            check=False,
            timeout=120,
        )
    except (OSError, subprocess.SubprocessError):
        return False
    return completed.returncode == 0


def relax_permissions(root: Path) -> int:
    """清掉整棵树的只读位并复位 ACL，返回处理过的条目数（用于日志/诊断）。

    ⚠️ 顺序不能反：先 `icacls /reset` 再逐个 `chmod`。反过来的话，ACL 受限的子项
    连 `chmod` 都会被拒绝，只读位清不掉，重试也就白做。
    """
    if not root.exists():
        return 0
    _reset_acl(root)
    touched = 0
    # 先子后父：父目录如果还是只读，删完子项再改它才不会被"目录非空"挡住的伪造错误干扰。
    for path in sorted(root.rglob("*"), key=lambda item: len(item.parts), reverse=True):
        try:
            path.chmod(stat.S_IWRITE | stat.S_IREAD)
        except OSError:
            continue
        touched += 1
    try:
        root.chmod(stat.S_IWRITE | stat.S_IREAD)
    except OSError:
        pass
    else:
        touched += 1
    return touched


def wipe_tree(path: Path, *, attempts: int = _WIPE_ATTEMPTS) -> bool:
    """删除整棵目录树；返回 `True` 表示「现在不存在了」。

    幂等：路径本来就不存在时返回 `True` —— 清理代码不该逼调用方先判存在。
    删不掉时返回 `False` 而**不抛异常**：调用方（conftest / 回收逻辑）要能继续
    跑完自己的收尾，而不是把一次清理失败升级成测试失败。
    """
    if not path.exists():
        return True
    for attempt in range(attempts):
        try:
            shutil.rmtree(path)
            return True
        except OSError:
            if attempt + 1 == attempts:
                break
            relax_permissions(path)
            # 指数退避：0.2 / 0.4 / 0.8s。等的是「别的进程把手松开」，固定短间隔
            # 只会把同一个失败连打三遍。
            time.sleep(0.2 * (2**attempt))
    return not path.exists()


def runtime_dir(root: Path, pid: int | None = None) -> Path:
    """本轮运行独占的 basetemp：`<root>/run-<pid>`。

    为什么不让所有进程共用一个 basetemp：`--basetemp` 在**启动时**会整个删掉重来。
    两轮 pytest 并发（比如 pre-commit 钩子和你手边的一次调试）时，后启动的那轮会把
    前一轮正在用的目录删除 —— 2026-12-04 那批 `assert not self._finalizers` 就是
    这么来的。按 pid 分目录后，互不影响。
    """
    return root / f"run-{os.getpid() if pid is None else pid}"


def _windows_pid_alive(pid: int) -> bool:
    """Windows 上判断 pid 是否存活。

    ⚠️ 不能用 `os.kill(pid, 0)`：在 Windows 上它走的是 `TerminateProcess`，
    「探活」会直接把对方**杀掉**（只是退出码是 0）。所以这里用
    `OpenProcess + GetExitCodeProcess`，只查询、不触碰。
    """
    import ctypes

    kernel32 = ctypes.windll.kernel32  # type: ignore[attr-defined]
    process_query_limited_information = 0x1000
    still_active = 259
    handle = kernel32.OpenProcess(process_query_limited_information, False, pid)
    if not handle:
        return False
    try:
        exit_code = ctypes.c_ulong()
        if not kernel32.GetExitCodeProcess(handle, ctypes.byref(exit_code)):
            return True  # 查不到就保守认为活着，宁可留住也不误删
        return bool(exit_code.value == still_active)
    finally:
        kernel32.CloseHandle(handle)


def process_alive(pid: int) -> bool:
    """该 pid 是否仍存活；判断不了时返回 `True`（保守）。"""
    if pid <= 0 or pid == os.getpid():
        return True
    if os.name == "nt":
        return _windows_pid_alive(pid)
    try:
        os.kill(pid, 0)  # POSIX 上 signal 0 只探活，不会真的发信号
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def _owner_pid(name: str) -> int | None:
    """从 `run-<pid>` 里取出 pid；名字不是这个形态就返回 `None`。"""
    prefix, _, suffix = name.partition("-")
    if prefix != "run" or not suffix.isdigit():
        return None
    return int(suffix)


def sweep_stale(
    root: Path,
    *,
    keep: Path | None = None,
    max_age: float = STALE_SECONDS,
    now: float | None = None,
    reap_abandoned: bool = False,
) -> list[Path]:
    """回收 `root` 下的残留目录，返回被删掉的路径列表。

    两条判据取「或」：

    * **属主已退出**（`reap_abandoned=True` 时）：目录名带 pid，进程都没了就没人在用，
      立刻回收。这是「跑完自动清」真正的兜底 —— 实测存在「收尾时删掉、十几秒后又
      被重建」的偶发现象（延迟写入一类），只靠收尾那次删不掉；
    * **超过 `max_age`**：兜住「属主 pid 被系统复用」这种罕见情况。

    `keep` 显式保护本轮目录；删除失败静默跳过 —— 回收是尽力而为，不该反过来让
    当前这轮失败。
    """
    if not root.is_dir():
        return []
    moment = time.time() if now is None else now
    protected = keep.resolve() if keep is not None else None
    removed: list[Path] = []
    for child in sorted(root.iterdir()):
        if not child.is_dir():
            continue
        if protected is not None and child.resolve() == protected:
            continue
        try:
            age = moment - child.stat().st_mtime
        except OSError:
            continue
        owner = _owner_pid(child.name) if reap_abandoned else None
        abandoned = owner is not None and not process_alive(owner)
        if (abandoned or age >= max_age) and wipe_tree(child):
            removed.append(child)
    return removed
