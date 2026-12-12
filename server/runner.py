"""在本机子进程里执行用户代码：运行单测或直接执行脚本。

每次执行都在独立的临时目录里进行，子进程受超时和内存上限约束，
启动前检查主机可用内存和磁盘剩余空间。
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path

import psutil

ROOT = Path(__file__).resolve().parent.parent
PROBLEMS = ROOT / "problems"
SOLUTIONS = ROOT / "solutions"
PYTHON = sys.executable

DEFAULT_TIMEOUT = float(os.environ.get("CRUCIBLE_TIMEOUT", 90))
MEM_LIMIT = int(float(os.environ.get("CRUCIBLE_MEM_LIMIT_GB", 6)) * 2**30)
MIN_FREE_MEM = int(float(os.environ.get("CRUCIBLE_MIN_FREE_MEM_GB", 3)) * 2**30)
MIN_FREE_DISK = int(float(os.environ.get("CRUCIBLE_MIN_FREE_DISK_GB", 0)) * 2**30)
OUTPUT_LIMIT = 64 * 1024

_slots = threading.BoundedSemaphore(int(os.environ.get("CRUCIBLE_PARALLEL", 2)))


class ResourceError(RuntimeError):
    pass


def _check_host(wait: float = 120.0):
    deadline = time.time() + wait
    free_mem = psutil.virtual_memory().available
    while free_mem < MIN_FREE_MEM and time.time() < deadline:
        time.sleep(1.0)
        free_mem = psutil.virtual_memory().available
    if free_mem < MIN_FREE_MEM:
        raise ResourceError(f"主机可用内存只剩 {free_mem / 2**30:.1f} GB，低于 {MIN_FREE_MEM / 2**30:.0f} GB，暂停执行")
    free_disk = shutil.disk_usage(ROOT).free
    if free_disk < MIN_FREE_DISK:
        raise ResourceError(f"磁盘剩余 {free_disk / 2**30:.0f} GB，低于 {MIN_FREE_DISK / 2**30:.0f} GB，暂停执行")


def _tree_rss(proc: psutil.Process) -> int:
    total = 0
    try:
        procs = [proc] + proc.children(recursive=True)
    except psutil.Error:
        return 0
    for p in procs:
        try:
            total += p.memory_info().rss
        except psutil.Error:
            pass
    return total


def _kill_tree(proc: psutil.Process):
    try:
        procs = proc.children(recursive=True) + [proc]
    except psutil.Error:
        procs = [proc]
    for p in procs:
        try:
            p.kill()
        except psutil.Error:
            pass


def _trim(text: str) -> str:
    if len(text) <= OUTPUT_LIMIT:
        return text
    return text[:OUTPUT_LIMIT] + "\n...（输出过长，已截断）"


SANDBOX = sys.platform == "darwin" and shutil.which("sandbox-exec") and os.environ.get("CRUCIBLE_SANDBOX", "1") != "0"


def _sandbox_profile(cwd: Path) -> str:
    """macOS sandbox：禁止联网；主目录下只能读 venv 和 Python 安装目录；只能写本次的临时目录。"""
    home = os.path.realpath(os.path.expanduser("~"))
    venv = os.path.realpath(sys.prefix)
    base = os.path.realpath(sys.base_prefix)
    tmp = os.path.realpath(cwd)
    q = lambda p: '"' + p.replace("\\", "\\\\").replace('"', '\\"') + '"'
    return f"""(version 1)
(allow default)
(deny network*)
(deny file-write*)
(allow file-write* (subpath {q(tmp)}) (literal "/dev/null") (literal "/dev/zero") (regex #"^/dev/fd/") (regex #"^/dev/tty") (regex #"^/private/tmp/__KMP_REGISTERED_LIB_"))
(deny file-read-data (subpath {q(home)}))
(allow file-read-data (subpath {q(venv)}) (subpath {q(base)}) (subpath {q(tmp)}))
"""


def _run(cmd, cwd: Path, timeout: float, extra_env=None):
    env = dict(os.environ)
    if SANDBOX:
        cmd = ["sandbox-exec", "-p", _sandbox_profile(cwd)] + list(cmd)
        env["HOME"] = str(cwd)
        env["TMPDIR"] = str(cwd)
        env["XDG_CACHE_HOME"] = str(cwd)
    env.update(
        {
            "PYTHONPATH": str(cwd),
            "PYTHONDONTWRITEBYTECODE": "1",
            "PYTHONUNBUFFERED": "1",
            "OMP_NUM_THREADS": "4",
            "MKL_NUM_THREADS": "4",
            "PYTORCH_ENABLE_MPS_FALLBACK": "1",
        }
    )
    if extra_env:
        env.update(extra_env)
    out_path = cwd / "_stdout.txt"
    err_path = cwd / "_stderr.txt"
    peak = 0
    killed = None
    t0 = time.time()
    with open(out_path, "w") as fo, open(err_path, "w") as fe:
        popen = subprocess.Popen(cmd, cwd=cwd, env=env, stdout=fo, stderr=fe, start_new_session=True)
        ps = psutil.Process(popen.pid)
        while popen.poll() is None:
            rss = _tree_rss(ps)
            peak = max(peak, rss)
            if rss > MEM_LIMIT:
                killed = f"内存占用 {rss / 2**30:.2f} GB 超过上限 {MEM_LIMIT / 2**30:.0f} GB，进程已终止"
                _kill_tree(ps)
                break
            if psutil.virtual_memory().available < MIN_FREE_MEM // 2:
                killed = "主机可用内存不足，进程已终止"
                _kill_tree(ps)
                break
            if time.time() - t0 > timeout:
                killed = f"运行超过 {timeout:.0f} 秒，进程已终止"
                _kill_tree(ps)
                break
            time.sleep(0.05)
        popen.wait()
    elapsed = time.time() - t0
    return {
        "returncode": popen.returncode,
        "stdout": _trim(out_path.read_text(errors="replace")),
        "stderr": _trim(err_path.read_text(errors="replace")),
        "killed": killed,
        "elapsed": round(elapsed, 3),
        "peak_mem_mb": round(peak / 2**20, 1),
    }


def _load_meta(slug: str) -> dict:
    return json.loads((PROBLEMS / slug / "meta.json").read_text())


def run_tests(slug: str, code: str, timeout: float | None = None) -> dict:
    """把 code 写成 solution.py，跑该题的 test_solution.py。"""
    pdir = PROBLEMS / slug
    meta = _load_meta(slug)
    timeout = timeout or float(meta.get("timeout", DEFAULT_TIMEOUT))
    _check_host()
    with _slots, tempfile.TemporaryDirectory(prefix="crucible_") as tmp:
        tmp = Path(tmp)
        (tmp / "solution.py").write_text(code)
        shutil.copy(pdir / "test_solution.py", tmp / "test_solution.py")
        for extra in pdir.glob("fixture_*"):
            shutil.copy(extra, tmp / extra.name)
        shutil.copy(Path(__file__).parent / "runner_conftest.py", tmp / "conftest.py")
        report = tmp / "_report.json"
        proc = _run(
            [PYTHON, "-m", "pytest", "-q", "--tb=short", "-p", "no:cacheprovider", "test_solution.py"],
            tmp,
            timeout,
            {"CRUCIBLE_REPORT": str(report)},
        )
        data = json.loads(report.read_text()) if report.exists() else {"tests": [], "collect_errors": []}
    tests = data.get("tests", [])
    passed = sum(t["status"] == "passed" for t in tests)
    total = len(tests)
    if proc["killed"]:
        verdict = "运行中止"
    elif data.get("collect_errors") or (total == 0 and proc["returncode"] != 0):
        verdict = "编译错误"
    elif total and passed == total:
        verdict = "通过"
    else:
        verdict = "未通过"
    return {
        "mode": "submit",
        "verdict": verdict,
        "passed": passed,
        "total": total,
        "tests": tests,
        "collect_errors": data.get("collect_errors", []),
        "stdout": proc["stdout"],
        "stderr": proc["stderr"],
        "killed": proc["killed"],
        "elapsed": proc["elapsed"],
        "peak_mem_mb": proc["peak_mem_mb"],
    }


def run_script(slug: str, code: str, timeout: float | None = None) -> dict:
    """把 code 当作脚本直接执行（会进入 if __name__ == "__main__" 分支）。"""
    meta = _load_meta(slug)
    timeout = timeout or float(meta.get("timeout", DEFAULT_TIMEOUT))
    _check_host()
    with _slots, tempfile.TemporaryDirectory(prefix="crucible_") as tmp:
        tmp = Path(tmp)
        (tmp / "solution.py").write_text(code)
        for extra in (PROBLEMS / slug).glob("fixture_*"):
            shutil.copy(extra, tmp / extra.name)
        proc = _run([PYTHON, "solution.py"], tmp, timeout)
    proc["mode"] = "run"
    proc["verdict"] = "运行中止" if proc["killed"] else ("运行完成" if proc["returncode"] == 0 else "运行出错")
    return proc
