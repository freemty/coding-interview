"""Crucible 后端：题库、草稿、提交记录，以及本机代码执行。

启动：.venv/bin/uvicorn server.app:app --port 8765
"""
from __future__ import annotations

import hashlib
import json
import os
import threading
import time
from pathlib import Path

import psutil
import shutil
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, HTMLResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from . import runner

ROOT = runner.ROOT
DATA = ROOT / "data"
DRAFTS = DATA / "drafts"
NOTES = DATA / "notes"
SUBS = DATA / "submissions"
PROGRESS = DATA / "progress.json"
for d in (DRAFTS, NOTES, SUBS):
    d.mkdir(parents=True, exist_ok=True)

CATEGORIES = [
    {"id": "basics", "name": "基础层"},
    {"id": "losses", "name": "损失函数"},
    {"id": "transformer", "name": "Transformer 和 LLM"},
    {"id": "tensor", "name": "张量操作（不写 Python 循环）"},
    {"id": "algorithms", "name": "算法和数据结构"},
    {"id": "robotics", "name": "机器人与具身（NumPy / PyTorch）"},
    {"id": "classic_ml", "name": "经典机器学习（NumPy）"},
]
CAT_RANK = {c["id"]: i for i, c in enumerate(CATEGORIES)}
FREQ_RANK = {"必考": 0, "常考": 1, "偶尔考": 2}

_lock = threading.Lock()
app = FastAPI(title="Crucible")

# 网页版（GitHub Pages）把依赖 PyTorch 的题发到这里判题，需要允许它的来源跨域访问。
# 例如 CRUCIBLE_CORS_ORIGINS=https://freemty.github.io；不设置时不开跨域。
CORS_ORIGINS = [o.strip() for o in os.environ.get("CRUCIBLE_CORS_ORIGINS", "").split(",") if o.strip()]
if CORS_ORIGINS:
    app.add_middleware(CORSMiddleware, allow_origins=CORS_ORIGINS, allow_methods=["GET", "POST"],
                       allow_headers=["Content-Type"])
MAX_CODE_BYTES = 200_000


def _valid_slug(slug: str) -> Path:
    pdir = runner.PROBLEMS / slug
    if "/" in slug or ".." in slug or not (pdir / "meta.json").exists():
        raise HTTPException(404, f"题目 {slug} 不存在")
    return pdir


def _progress() -> dict:
    if PROGRESS.exists():
        return json.loads(PROGRESS.read_text())
    return {}


def _save_progress(p: dict):
    tmp = PROGRESS.with_suffix(".tmp")
    tmp.write_text(json.dumps(p, ensure_ascii=False, indent=1))
    tmp.replace(PROGRESS)


def _all_meta() -> list[dict]:
    items = []
    for pdir in runner.PROBLEMS.iterdir():
        mf = pdir / "meta.json"
        if not mf.exists():
            continue
        m = json.loads(mf.read_text())
        m["slug"] = pdir.name
        items.append(m)
    items.sort(key=lambda m: (CAT_RANK.get(m["category"], 99), m.get("order", 99)))
    for i, m in enumerate(items, 1):
        m["number"] = i
    practice = sorted(items, key=lambda m: (FREQ_RANK.get(m["frequency"], 9), CAT_RANK.get(m["category"], 99), m.get("order", 99)))
    for i, m in enumerate(practice, 1):
        m["practice_rank"] = i
    return items


class CodeBody(BaseModel):
    code: str


class NoteBody(BaseModel):
    text: str


@app.get("/api/problems")
def list_problems():
    prog = _progress()
    items = _all_meta()
    for m in items:
        p = prog.get(m["slug"], {})
        m["status"] = p.get("status", "todo")
        m["best"] = p.get("best")
        m["attempts"] = p.get("attempts", 0)
        m["has_draft"] = (DRAFTS / f"{m['slug']}.py").exists()
    return {"categories": CATEGORIES, "problems": items}


@app.get("/api/problems/{slug}")
def get_problem(slug: str):
    pdir = _valid_slug(slug)
    meta = next(m for m in _all_meta() if m["slug"] == slug)
    draft = DRAFTS / f"{slug}.py"
    note = NOTES / f"{slug}.md"
    return {
        **meta,
        "statement": (pdir / "statement.md").read_text(),
        "template": (pdir / "template.py").read_text(),
        "draft": draft.read_text() if draft.exists() else None,
        "note": note.read_text() if note.exists() else "",
        "progress": _progress().get(slug, {}),
        "has_solution": (runner.SOLUTIONS / f"{slug}.py").exists(),
    }


@app.get("/api/problems/{slug}/solution")
def get_solution(slug: str):
    _valid_slug(slug)
    f = runner.SOLUTIONS / f"{slug}.py"
    if not f.exists():
        raise HTTPException(404, "这道题还没有参考答案")
    return {"code": f.read_text()}


@app.get("/api/problems/{slug}/tests")
def get_tests(slug: str):
    pdir = _valid_slug(slug)
    return {"code": (pdir / "test_solution.py").read_text()}


@app.put("/api/problems/{slug}/draft")
def save_draft(slug: str, body: CodeBody):
    _valid_slug(slug)
    (DRAFTS / f"{slug}.py").write_text(body.code)
    return {"ok": True, "saved_at": time.time()}


@app.delete("/api/problems/{slug}/draft")
def delete_draft(slug: str):
    _valid_slug(slug)
    (DRAFTS / f"{slug}.py").unlink(missing_ok=True)
    return {"ok": True}


@app.put("/api/problems/{slug}/note")
def save_note(slug: str, body: NoteBody):
    _valid_slug(slug)
    (NOTES / f"{slug}.md").write_text(body.text)
    return {"ok": True}


def _exec(fn, slug, code):
    try:
        return fn(slug, code)
    except runner.ResourceError as e:
        raise HTTPException(503, str(e))


@app.post("/api/problems/{slug}/run")
def run_code(slug: str, body: CodeBody):
    _valid_slug(slug)
    (DRAFTS / f"{slug}.py").write_text(body.code)
    return _exec(runner.run_script, slug, body.code)


@app.post("/api/problems/{slug}/submit")
def submit(slug: str, body: CodeBody):
    _valid_slug(slug)
    (DRAFTS / f"{slug}.py").write_text(body.code)
    result = _exec(runner.run_tests, slug, body.code)
    now = time.time()
    record = {
        "time": now,
        "verdict": result["verdict"],
        "passed": result["passed"],
        "total": result["total"],
        "elapsed": result["elapsed"],
        "peak_mem_mb": result["peak_mem_mb"],
        "code": body.code,
    }
    with _lock:
        with open(SUBS / f"{slug}.jsonl", "a") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
        prog = _progress()
        p = prog.setdefault(slug, {"status": "todo", "attempts": 0})
        p["attempts"] = p.get("attempts", 0) + 1
        p["last"] = now
        if result["verdict"] == "通过":
            p["status"] = "solved"
            p.setdefault("first_solved", now)
        elif p.get("status") != "solved":
            p["status"] = "attempted"
        best = p.get("best") or [0, 0]
        if result["total"] and result["passed"] / result["total"] >= (best[0] / best[1] if best[1] else 0):
            p["best"] = [result["passed"], result["total"]]
        _save_progress(prog)
    return result


@app.post("/api/judge/{slug}/{mode}")
def judge(slug: str, mode: str, body: CodeBody):
    """给网页版用的无状态判题接口：不写草稿、提交记录和进度，只返回执行结果。"""
    _valid_slug(slug)
    if mode not in ("run", "submit"):
        raise HTTPException(404, f"不支持的操作 {mode}")
    if len(body.code.encode()) > MAX_CODE_BYTES:
        raise HTTPException(413, "代码太长")
    return _exec(runner.run_script if mode == "run" else runner.run_tests, slug, body.code)


@app.get("/api/health")
def health():
    return {"ok": True}


@app.get("/api/problems/{slug}/submissions")
def list_submissions(slug: str):
    _valid_slug(slug)
    f = SUBS / f"{slug}.jsonl"
    if not f.exists():
        return {"submissions": []}
    rows = [json.loads(l) for l in f.read_text().splitlines() if l.strip()]
    return {"submissions": rows[::-1][:50]}


@app.post("/api/problems/{slug}/reset")
def reset_progress(slug: str):
    _valid_slug(slug)
    with _lock:
        prog = _progress()
        prog.pop(slug, None)
        _save_progress(prog)
    return {"ok": True}


@app.get("/api/host")
def host_status():
    vm = psutil.virtual_memory()
    return {
        "mem_available_gb": round(vm.available / 2**30, 1),
        "mem_total_gb": round(vm.total / 2**30, 1),
        "disk_free_gb": round(shutil.disk_usage(ROOT).free / 2**30, 0),
        "python": runner.PYTHON,
    }


WEB = ROOT / "web"
app.mount("/static", StaticFiles(directory=WEB), name="static")


def _index_html():
    """index.html 里的静态文件地址带上内容哈希，文件一改地址就变，CDN 和浏览器不会用到旧版本"""
    html = (WEB / "index.html").read_text()
    for name in ("app.js", "style.css"):
        h = hashlib.sha1((WEB / name).read_bytes()).hexdigest()[:10]
        html = html.replace(f"/static/{name}", f"/static/{name}?v={h}")
    return HTMLResponse(html, headers={"Cache-Control": "no-cache"})


@app.get("/")
def index():
    return _index_html()


@app.get("/p/{slug}")
def index_problem(slug: str):
    return _index_html()
