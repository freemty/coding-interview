"""构建网页版（GitHub Pages）：静态题库 JSON + 前端 + 浏览器内判题（Pyodide）。

用法：
    python3 scripts/build_static.py --base /coding-interview --out _site
    python3 -m http.server -d _site 8000     # 本地预览时用 --base ""

只依赖标准库。不依赖 PyTorch 的题在浏览器里判题，依赖 PyTorch 的题只能看题、单测和参考答案。
"""
import argparse
import ast
import hashlib
import json
import re
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PROBLEMS = ROOT / "problems"
SOLUTIONS = ROOT / "solutions"
WEB = ROOT / "web"
FREQ_RANK = {"必考": 0, "常考": 1, "偶尔考": 2}
TORCH_IMPORT = re.compile(r"^\s*(import torch\b|from torch\b)", re.M)
STATIC_FILES = ["app.js", "style.css", "static-api.js", "pyodide-worker.js"]


def load_categories() -> list[dict]:
    """从 server/app.py 读出 CATEGORIES 字面量，免得构建时要装 FastAPI。"""
    tree = ast.parse((ROOT / "server" / "app.py").read_text())
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(getattr(t, "id", None) == "CATEGORIES" for t in node.targets):
            return ast.literal_eval(node.value)
    raise SystemExit("server/app.py 里找不到 CATEGORIES")


def load_problems(categories: list[dict]) -> list[dict]:
    cat_rank = {c["id"]: i for i, c in enumerate(categories)}
    items = []
    for pdir in sorted(PROBLEMS.iterdir()):
        mf = pdir / "meta.json"
        if not mf.exists():
            continue
        m = json.loads(mf.read_text())
        m["slug"] = pdir.name
        items.append(m)
    items.sort(key=lambda m: (cat_rank.get(m["category"], 99), m.get("order", 99)))
    for i, m in enumerate(items, 1):
        m["number"] = i
    practice = sorted(items, key=lambda m: (FREQ_RANK.get(m["frequency"], 9), cat_rank.get(m["category"], 99), m.get("order", 99)))
    for i, m in enumerate(practice, 1):
        m["practice_rank"] = i
    return items


def problem_payload(slug: str, conftest: str) -> dict:
    pdir = PROBLEMS / slug
    tests = (pdir / "test_solution.py").read_text()
    sol_file = SOLUTIONS / f"{slug}.py"
    solution = sol_file.read_text() if sol_file.exists() else None
    fixtures = {f.name: f.read_text() for f in sorted(pdir.glob("fixture_*"))}
    return {
        "statement": (pdir / "statement.md").read_text(),
        "template": (pdir / "template.py").read_text(),
        "tests": tests,
        "solution": solution,
        "fixtures": fixtures,
        "conftest": conftest,
        "needs_torch": bool(TORCH_IMPORT.search(tests) or (solution and TORCH_IMPORT.search(solution))),
    }


def build_index_html(base: str, hashes: dict, backend: str = "") -> str:
    html = (WEB / "index.html").read_text()
    for name, h in hashes.items():
        html = html.replace(f"/static/{name}", f"{base}/static/{name}?v={h}")
    html = html.replace('class="brand" href="/"', f'class="brand" href="{base}/"')
    boot = (f'<script>window.CRUCIBLE_BASE = {json.dumps(base)}; window.CRUCIBLE_BACKEND = {json.dumps(backend)};</script>\n'
            f'<script src="{base}/static/static-api.js?v={hashes["static-api.js"]}"></script>\n')
    app_tag = f'<script src="{base}/static/app.js'
    if app_tag not in html:
        raise SystemExit("index.html 里找不到 app.js 的 script 标签")
    return html.replace(app_tag, boot + app_tag, 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="/coding-interview", help="站点路径前缀，根域名部署时传空字符串")
    ap.add_argument("--out", default="_site")
    ap.add_argument("--backend", default="", help="判题后端地址，依赖 PyTorch 的题发到这里；为空时这些题只能看题")
    args = ap.parse_args()
    base = args.base.rstrip("/")
    out = Path(args.out).resolve()
    shutil.rmtree(out, ignore_errors=True)
    (out / "static").mkdir(parents=True)
    (out / "data" / "p").mkdir(parents=True)

    categories = load_categories()
    problems = load_problems(categories)
    conftest = (ROOT / "server" / "runner_conftest.py").read_text()
    torch_count = 0
    for m in problems:
        payload = problem_payload(m["slug"], conftest)
        m["needs_torch"] = payload["needs_torch"]
        torch_count += payload["needs_torch"]
        (out / "data" / "p" / f"{m['slug']}.json").write_text(json.dumps(payload, ensure_ascii=False))
    (out / "data" / "index.json").write_text(json.dumps({"categories": categories, "problems": problems}, ensure_ascii=False))

    hashes = {}
    for name in STATIC_FILES:
        data = (WEB / name).read_bytes()
        hashes[name] = hashlib.sha1(data).hexdigest()[:10]
        (out / "static" / name).write_bytes(data)
    html = build_index_html(base, hashes, args.backend.rstrip("/"))
    (out / "index.html").write_text(html)
    (out / "404.html").write_text(html)        # GitHub Pages 没有服务端路由，/p/<slug> 深链接走 404.html
    (out / ".nojekyll").write_text("")
    print(f"已构建 {len(problems)} 道题到 {out}（其中 {len(problems) - torch_count} 道可在浏览器判题，{torch_count} 道依赖 PyTorch 只能看题）")


if __name__ == "__main__":
    main()
