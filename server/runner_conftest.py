"""pytest 插件：把每个用例的结果写成 JSON，供后端读取。运行时被复制为 conftest.py。"""
import json
import os
import time

import pytest

_results = []
_collect_errors = []
_t0 = time.time()


def _trim(text, limit=6000):
    text = text or ""
    return text if len(text) <= limit else text[:limit] + "\n...（输出过长，已截断）"


@pytest.hookimpl(hookwrapper=True)
def pytest_runtest_makereport(item, call):
    outcome = yield
    rep = outcome.get_result()
    fn = getattr(item, "function", None)
    rep.crucible_doc = ((fn.__doc__ if fn else "") or "").strip()


def pytest_runtest_logreport(report):
    if report.when == "call" or (report.when != "call" and report.outcome == "failed"):
        status = report.outcome
        if report.when != "call" and status == "failed":
            status = "error"
        _results.append(
            {
                "name": report.nodeid.split("::", 1)[-1],
                "doc": getattr(report, "crucible_doc", ""),
                "status": status,
                "duration": round(report.duration, 4),
                "message": _trim(report.longreprtext) if status != "passed" else "",
                "stdout": _trim(report.capstdout, 3000),
            }
        )


def pytest_collectreport(report):
    if report.failed:
        _collect_errors.append(_trim(report.longreprtext))


def pytest_sessionfinish(session, exitstatus):
    path = os.environ.get("CRUCIBLE_REPORT")
    if not path:
        return
    with open(path, "w") as f:
        json.dump(
            {
                "tests": _results,
                "collect_errors": _collect_errors,
                "elapsed": round(time.time() - _t0, 3),
                "exitstatus": int(exitstatus),
            },
            f,
            ensure_ascii=False,
        )
