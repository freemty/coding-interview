"""校验题库：参考答案必须全部通过，空白模板必须至少有一个用例不通过。

用法：
    .venv/bin/python scripts/check.py                 # 全部题目
    .venv/bin/python scripts/check.py --category basics
    .venv/bin/python scripts/check.py layernorm rmsnorm
"""
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from server.runner import PROBLEMS, SOLUTIONS, run_tests  # noqa: E402

REQUIRED = ["meta.json", "statement.md", "template.py", "test_solution.py"]
META_KEYS = {"title", "category", "frequency", "order"}
CATEGORIES = {"basics", "losses", "transformer", "tensor", "algorithms", "robotics", "classic_ml"}
FREQS = {"必考", "常考", "偶尔考"}


def check(slug: str, verbose: bool) -> bool:
    pdir = PROBLEMS / slug
    problems = []
    for name in REQUIRED:
        if not (pdir / name).exists():
            problems.append(f"缺少 {name}")
    sol = SOLUTIONS / f"{slug}.py"
    if not sol.exists():
        problems.append(f"缺少 solutions/{slug}.py")
    if problems:
        print(f"[失败] {slug}: " + "；".join(problems))
        return False
    meta = json.loads((pdir / "meta.json").read_text())
    missing = META_KEYS - meta.keys()
    if missing or meta["category"] not in CATEGORIES or meta["frequency"] not in FREQS:
        print(f"[失败] {slug}: meta.json 字段不合规 {meta}")
        return False

    if (pdir / "template.py").read_text().strip():
        print(f"[失败] {slug}: template.py 必须是空文件")
        return False

    ref = run_tests(slug, sol.read_text())
    tpl = run_tests(slug, (pdir / "template.py").read_text())
    ok = ref["verdict"] == "通过" and tpl["verdict"] != "通过" and ref["total"] >= 3
    tag = "通过" if ok else "失败"
    print(
        f"[{tag}] {slug}: 参考答案 {ref['passed']}/{ref['total']} ({ref['elapsed']}s, {ref['peak_mem_mb']}MB)，"
        f"模板 {tpl['passed']}/{tpl['total']} ({tpl['verdict']})"
    )
    if not ok or verbose:
        if ref["total"] < 3:
            print("    用例少于 3 个")
        for t in ref["tests"]:
            if t["status"] != "passed":
                print(f"    参考答案失败 {t['name']}:\n" + "\n".join("      " + l for l in t["message"].splitlines()[-25:]))
        for e in ref["collect_errors"]:
            print("    收集错误:\n" + "\n".join("      " + l for l in e.splitlines()[-25:]))
        if ref["killed"]:
            print("    " + ref["killed"])
        if ref["stderr"].strip() and ref["verdict"] != "通过":
            print("    stderr:\n" + "\n".join("      " + l for l in ref["stderr"].splitlines()[-20:]))
        if tpl["verdict"] == "通过":
            print("    空白模板竟然全部通过，单测没有约束力")
    return ok


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("slugs", nargs="*")
    ap.add_argument("--category")
    ap.add_argument("-v", "--verbose", action="store_true")
    args = ap.parse_args()
    slugs = args.slugs or sorted(p.name for p in PROBLEMS.iterdir() if (p / "meta.json").exists())
    if args.category:
        slugs = [s for s in slugs if json.loads((PROBLEMS / s / "meta.json").read_text())["category"] == args.category]
    results = [check(s, args.verbose) for s in slugs]
    print(f"\n{sum(results)}/{len(results)} 道题校验通过")
    sys.exit(0 if all(results) else 1)


if __name__ == "__main__":
    main()
