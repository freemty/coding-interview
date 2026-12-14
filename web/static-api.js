// 网页版（GitHub Pages）的后端替身：题库读构建时生成的 JSON，草稿、笔记、提交记录和进度存在 localStorage，
// 执行代码交给 pyodide-worker.js。只在静态构建的 index.html 里加载；本机 FastAPI 版不加载这个文件。
(function () {
  const BASE = (window.CRUCIBLE_BASE || "").replace(/\/$/, "");
  const KEY = "crucible.static.";
  const NO_TORCH_MSG = "这道题需要 PyTorch。浏览器里的 Pyodide 没有 PyTorch，而且没有配置判题后端，只能看题、看单测和参考答案。";
  // 依赖 PyTorch 的题发到判题后端（本仓库的 FastAPI 服务，/api/judge 接口）。
  // 地址在构建时写进 window.CRUCIBLE_BACKEND；也可以在浏览器控制台用
  // localStorage.setItem("crucible.static.backend", JSON.stringify("https://...")) 临时改。
  const backendUrl = () => (load("backend", null) || window.CRUCIBLE_BACKEND || "").replace(/\/$/, "");
  const LOAD_ALLOWANCE_MS = 120000;   // 首次加载 Pyodide、numpy、pytest 的时间不计入超时

  const load = (k, d) => { try { const v = localStorage.getItem(KEY + k); return v == null ? d : JSON.parse(v); } catch { return d; } };
  const save = (k, v) => { try { localStorage.setItem(KEY + k, JSON.stringify(v)); } catch {} };

  let indexPromise = null;
  const probCache = {};
  async function fetchJSON(path) {
    const res = await fetch(BASE + path);
    if (!res.ok) throw new Error(`加载 ${path} 失败（${res.status}）`);
    return res.json();
  }
  const getIndex = () => (indexPromise ||= fetchJSON("/data/index.json"));
  async function getProblem(slug) {
    const idx = await getIndex();
    if (!idx.problems.some((p) => p.slug === slug)) throw new Error(`题目 ${slug} 不存在`);
    return (probCache[slug] ||= fetchJSON(`/data/p/${slug}.json`));
  }

  /* ---------- Pyodide worker ---------- */
  let worker = null;
  let seq = 0;
  const pending = new Map();
  function startWorker() {
    worker = new Worker(`${BASE}/static/pyodide-worker.js`, { type: "module" });
    worker.onmessage = (e) => {
      const { id, started, result, error } = e.data;
      const job = pending.get(id);
      if (!job) return;
      if (started) { job.onStart(); return; }
      pending.delete(id);
      job.done();
      if (error) {
        // Python 崩溃（例如栈溢出）后这个 Pyodide 实例不能再用，丢掉 worker，下次执行时重新加载
        worker.terminate();
        worker = null;
        job.resolve({ timedOut: `Python 运行环境崩溃（${error.slice(0, 200)}），已重启，可以再试一次` });
      } else job.resolve(result);
    };
    worker.onerror = (e) => {
      for (const job of pending.values()) { job.done(); job.reject(new Error("Pyodide 加载失败：" + (e.message || "未知错误"))); }
      pending.clear();
      worker = null;
    };
  }
  function execute(mode, code, files, timeoutSec) {
    if (!worker) startWorker();
    const id = ++seq;
    return new Promise((resolve, reject) => {
      let timer = null;
      const kill = (why) => {
        pending.delete(id);
        worker && worker.terminate();
        worker = null;
        resolve({ timedOut: why });
      };
      const loadTimer = setTimeout(() => kill("加载 Pyodide 超时，检查网络后重试"), LOAD_ALLOWANCE_MS);
      pending.set(id, {
        resolve, reject,
        onStart: () => { clearTimeout(loadTimer); timer = setTimeout(() => kill(`超过 ${timeoutSec} 秒，已终止`), timeoutSec * 1000); },
        done: () => { clearTimeout(loadTimer); clearTimeout(timer); },
      });
      worker.postMessage({ id, mode, code, files });
    });
  }

  /* ---------- 本地存储 ---------- */
  const progress = () => load("progress", {});
  const drafts = () => load("drafts", {});
  const notes = () => load("notes", {});
  const subs = (slug) => load(`subs.${slug}`, []);

  function recordSubmission(slug, code, r) {
    const now = Date.now() / 1000;
    const list = subs(slug);
    save(`subs.${slug}`, [{ time: now, verdict: r.verdict, passed: r.passed, total: r.total, elapsed: r.elapsed, peak_mem_mb: 0, code }, ...list].slice(0, 50));
    const prog = progress();
    const p = { status: "todo", attempts: 0, ...(prog[slug] || {}) };
    p.attempts += 1;
    p.last = now;
    if (r.verdict === "通过") { p.status = "solved"; p.first_solved ||= now; }
    else if (p.status !== "solved") p.status = "attempted";
    const best = p.best || [0, 0];
    if (r.total && r.passed / r.total >= (best[1] ? best[0] / best[1] : 0)) p.best = [r.passed, r.total];
    save("progress", { ...prog, [slug]: p });
  }

  async function judgeRemote(slug, mode, code, timeoutSec) {
    const ctrl = new AbortController();
    const timer = setTimeout(() => ctrl.abort(), (timeoutSec + 120) * 1000);   // 后端休眠唤醒和排队留余量
    const fail = (msg) => mode === "run"
      ? { mode, verdict: "运行出错", returncode: 1, stdout: "", stderr: msg, killed: "", elapsed: 0, peak_mem_mb: 0 }
      : { mode, verdict: "编译错误", passed: 0, total: 0, tests: [], collect_errors: [msg], stdout: "", stderr: "", killed: "", elapsed: 0, peak_mem_mb: 0 };
    try {
      const res = await fetch(`${backendUrl()}/api/judge/${slug}/${mode}`, {
        method: "POST", headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ code }), signal: ctrl.signal,
      });
      if (!res.ok) {
        let detail = res.statusText;
        try { detail = (await res.json()).detail || detail; } catch {}
        return fail(`判题后端返回错误（${res.status}）：${detail}`);
      }
      return await res.json();
    } catch (e) {
      return fail(`连不上判题后端 ${backendUrl()}：${e.name === "AbortError" ? "超时" : e.message}。后端所在的电脑可能关机或网络断开。`);
    } finally {
      clearTimeout(timer);
    }
  }

  async function runOrSubmit(slug, mode, code) {
    save("drafts", { ...drafts(), [slug]: code });
    const p = await getProblem(slug);
    if (p.needs_torch && backendUrl()) {
      const r = await judgeRemote(slug, mode, code, p.timeout || 90);
      if (mode === "submit") recordSubmission(slug, code, r);
      return r;
    }
    if (p.needs_torch) {
      return mode === "run"
        ? { mode, verdict: "运行出错", returncode: 1, stdout: "", stderr: NO_TORCH_MSG, killed: "", elapsed: 0, peak_mem_mb: 0 }
        : { mode, verdict: "编译错误", passed: 0, total: 0, tests: [], collect_errors: [NO_TORCH_MSG], stdout: "", stderr: "", killed: "", elapsed: 0, peak_mem_mb: 0 };
    }
    const files = mode === "run" ? { ...p.fixtures } : { ...p.fixtures, "test_solution.py": p.tests, "conftest.py": p.conftest };
    let r = await execute(mode, code, files, p.timeout || 90);
    if (r.timedOut) {
      r = mode === "run"
        ? { mode, verdict: "运行中止", returncode: -1, stdout: "", stderr: "", killed: r.timedOut, elapsed: 0, peak_mem_mb: 0 }
        : { mode, verdict: "运行中止", passed: 0, total: 0, tests: [], collect_errors: [], stdout: "", stderr: "", killed: r.timedOut, elapsed: 0, peak_mem_mb: 0 };
    }
    if (mode === "submit") recordSubmission(slug, code, r);
    return r;
  }

  /* ---------- 路由 ---------- */
  async function handle(path, opts) {
    const method = (opts.method || "GET").toUpperCase();
    const body = opts.body || {};
    if (path === "/api/host") {
      return { label: backendUrl() ? "网页版 · NumPy 题在浏览器运行，PyTorch 题由后端运行" : "网页版 · 浏览器内运行（Pyodide，无 PyTorch）" };
    }
    if (path === "/api/problems") {
      const idx = await getIndex();
      const prog = progress();
      const dr = drafts();
      return {
        categories: idx.categories,
        problems: idx.problems.map((m) => {
          const p = prog[m.slug] || {};
          return { ...m, status: p.status || "todo", best: p.best || null, attempts: p.attempts || 0, has_draft: m.slug in dr };
        }),
      };
    }
    const m = path.match(/^\/api\/problems\/([\w-]+)(?:\/(\w+))?$/);
    if (!m) throw new Error(`网页版不支持 ${path}`);
    const [, slug, action] = m;
    if (!action && method === "GET") {
      const idx = await getIndex();
      const meta = idx.problems.find((x) => x.slug === slug);
      const p = await getProblem(slug);
      return { ...meta, statement: p.statement, template: p.template, draft: drafts()[slug] ?? null,
               note: notes()[slug] || "", progress: progress()[slug] || {}, has_solution: p.solution != null };
    }
    if (action === "solution") {
      const p = await getProblem(slug);
      if (p.solution == null) throw new Error("这道题还没有参考答案");
      return { code: p.solution };
    }
    if (action === "tests") return { code: (await getProblem(slug)).tests };
    if (action === "draft") {
      const d = drafts();
      if (method === "DELETE") { delete d[slug]; save("drafts", d); }
      else save("drafts", { ...d, [slug]: body.code });
      return { ok: true, saved_at: Date.now() / 1000 };
    }
    if (action === "note") { save("notes", { ...notes(), [slug]: body.text }); return { ok: true }; }
    if (action === "submissions") return { submissions: subs(slug) };
    if (action === "reset") { const prog = progress(); delete prog[slug]; save("progress", prog); return { ok: true }; }
    if (action === "run" || action === "submit") return runOrSubmit(slug, action, body.code || "");
    throw new Error(`网页版不支持 ${method} ${path}`);
  }

  window.crucibleStaticApi = (path, opts = {}) => handle(path, opts);
})();
