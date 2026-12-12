// 网页版判题：在浏览器的 Web Worker 里用 Pyodide 运行 solution.py 和 pytest 单测。
// Pyodide 自带 numpy 和 pytest，没有 PyTorch，所以只有不依赖 PyTorch 的题能在这里判题。
import { loadPyodide } from "https://cdn.jsdelivr.net/pyodide/v314.0.8/full/pyodide.mjs";

const PRELUDE = String.raw`
import io, json, os, sys, time, shutil, runpy, traceback
from contextlib import redirect_stdout, redirect_stderr

WORK = "/home/pyodide/crucible_run"
OUTPUT_LIMIT = 64 * 1024


def _trim(text):
    return text if len(text) <= OUTPUT_LIMIT else text[:OUTPUT_LIMIT] + "\n...（输出过长，已截断）"


def _prepare(code, files):
    shutil.rmtree(WORK, ignore_errors=True)
    os.makedirs(WORK)
    with open(f"{WORK}/solution.py", "w") as f:
        f.write(code)
    for name, content in files.items():
        with open(f"{WORK}/{name}", "w") as f:
            f.write(content)
    for m in ("solution", "test_solution", "conftest"):
        sys.modules.pop(m, None)
    sys.path.insert(0, WORK)
    os.chdir(WORK)


def _cleanup():
    os.chdir("/home/pyodide")
    if WORK in sys.path:
        sys.path.remove(WORK)


def crucible_run(mode, code, files):
    files = dict(files)
    out, err = io.StringIO(), io.StringIO()
    t0 = time.time()
    _prepare(code, files)
    try:
        if mode == "run":
            rc = 0
            with redirect_stdout(out), redirect_stderr(err):
                try:
                    runpy.run_path("solution.py", run_name="__main__")
                except SystemExit as e:
                    rc = e.code if isinstance(e.code, int) else (0 if e.code is None else 1)
                except BaseException:
                    traceback.print_exc()
                    rc = 1
            return json.dumps({
                "mode": "run", "returncode": rc, "stdout": _trim(out.getvalue()), "stderr": _trim(err.getvalue()),
                "killed": "", "elapsed": round(time.time() - t0, 3), "peak_mem_mb": 0,
                "verdict": "运行完成" if rc == 0 else "运行出错",
            }, ensure_ascii=False)

        import pytest
        report = f"{WORK}/_report.json"
        os.environ["CRUCIBLE_REPORT"] = report
        with redirect_stdout(out), redirect_stderr(err):
            rc = pytest.main(["-q", "--tb=short", "-p", "no:cacheprovider", "-p", "no:faulthandler",
                              "--capture=sys", "test_solution.py"])
        data = json.load(open(report)) if os.path.exists(report) else {"tests": [], "collect_errors": []}
        tests = data.get("tests", [])
        passed = sum(t["status"] == "passed" for t in tests)
        total = len(tests)
        if data.get("collect_errors") or (total == 0 and int(rc) != 0):
            verdict = "编译错误"
        elif total and passed == total:
            verdict = "通过"
        else:
            verdict = "未通过"
        return json.dumps({
            "mode": "submit", "verdict": verdict, "passed": passed, "total": total, "tests": tests,
            "collect_errors": data.get("collect_errors", []), "stdout": _trim(out.getvalue()),
            "stderr": _trim(err.getvalue()), "killed": "", "elapsed": round(time.time() - t0, 3), "peak_mem_mb": 0,
        }, ensure_ascii=False)
    finally:
        _cleanup()
`;

const ready = (async () => {
  const py = await loadPyodide();
  await py.loadPackage(["numpy", "pytest"]);
  py.runPython(PRELUDE);
  return py;
})();

self.onmessage = async (event) => {
  const { id, mode, code, files } = event.data;
  try {
    const py = await ready;
    self.postMessage({ id, started: true });
    const run = py.globals.get("crucible_run");
    const pyFiles = py.toPy(files || {});
    const result = run(mode, code, pyFiles);
    pyFiles.destroy();
    run.destroy();
    self.postMessage({ id, result: JSON.parse(result) });
  } catch (err) {
    self.postMessage({ id, error: String((err && err.message) || err) });
  }
};
