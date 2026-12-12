"use strict";

const MONACO_BASE = "https://cdnjs.cloudflare.com/ajax/libs/monaco-editor/0.45.0/min";
const FREQ_RANK = { "必考": 0, "常考": 1, "偶尔考": 2 };
const STATUS_TEXT = { solved: "已通过", attempted: "尝试过", todo: "未开始" };

const state = {
  categories: [],
  problems: [],
  catName: {},
  filter: { cat: "all", freq: "all", status: "all", q: "", sort: "practice" },
  current: null,
  editor: null,
  monaco: null,
  fontSize: Number(safeGet("crucible.font") || 14),
  saveTimer: null,
  noteTimer: null,
  busy: false,
};

function safeGet(k) { try { return localStorage.getItem(k); } catch { return null; } }
function safeSet(k, v) { try { localStorage.setItem(k, v); } catch {} }
const $ = (s) => document.querySelector(s);
const $$ = (s) => Array.from(document.querySelectorAll(s));
const CAT_SHORT = { basics: "基础层", losses: "损失函数", transformer: "Transformer 和 LLM", tensor: "张量操作", algorithms: "算法和数据结构", robotics: "机器人与具身", classic_ml: "经典机器学习" };
function inlineCode(s) { return esc(s || "").replace(/`([^`]+)`/g, "<code>$1</code>"); }
function esc(s) { return String(s ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c])); }

function toast(msg, ms = 2200) {
  const t = $("#toast");
  t.textContent = msg;
  t.classList.remove("hidden");
  clearTimeout(toast._t);
  toast._t = setTimeout(() => t.classList.add("hidden"), ms);
}

// 网页版（GitHub Pages）没有后端，static-api.js 提供同样的接口
const BASE = (window.CRUCIBLE_BASE || "").replace(/\/$/, "");

async function api(path, opts = {}) {
  if (window.crucibleStaticApi) return window.crucibleStaticApi(path, opts);
  const res = await fetch(path, {
    headers: { "Content-Type": "application/json" },
    ...opts,
    body: opts.body ? JSON.stringify(opts.body) : undefined,
  });
  if (!res.ok) {
    let detail = res.statusText;
    try { detail = (await res.json()).detail || detail; } catch {}
    throw new Error(detail);
  }
  return res.json();
}

/* ---------- 主题 ---------- */
function applyTheme(theme) {
  document.documentElement.dataset.theme = theme;
  $("#themeBtn").textContent = theme === "dark" ? "浅色" : "深色";
  if (state.monaco) state.monaco.editor.setTheme(theme === "dark" ? "vs-dark" : "vs");
  safeSet("crucible.theme", theme);
}

/* ---------- Markdown 和公式 ---------- */
function renderMarkdown(src) {
  const stash = [];
  const keep = (html) => `\u0000${stash.push(html) - 1}\u0000`;
  // 先保护代码，避免代码里的 $ 被当作公式
  const codes = [];
  let s = src.replace(/```[\s\S]*?```|`[^`\n]+`/g, (m) => `\u0001${codes.push(m) - 1}\u0001`);
  s = s.replace(/\$\$([\s\S]+?)\$\$/g, (_, tex) => keep(katexRender(tex, true)));
  s = s.replace(/(^|[^\\$])\$([^\n$]+?)\$/g, (_, pre, tex) => pre + keep(katexRender(tex, false)));
  s = s.replace(/\u0001(\d+)\u0001/g, (_, i) => codes[+i]);
  let html = marked.parse(s, { gfm: true });
  html = html.replace(/\u0000(\d+)\u0000/g, (_, i) => stash[+i]);
  return html;
}
function katexRender(tex, display) {
  try { return katex.renderToString(tex, { displayMode: display, throwOnError: false }); }
  catch { return esc(tex); }
}
function colorizeIn(el) {
  if (!state.monaco) return;
  el.querySelectorAll("pre code").forEach((c) => {
    const lang = (c.className.match(/language-(\w+)/) || [, "python"])[1];
    c.setAttribute("data-lang", lang === "py" ? "python" : lang);
    state.monaco.editor.colorizeElement(c, { theme: document.documentElement.dataset.theme === "dark" ? "vs-dark" : "vs" });
  });
}
async function codeBlock(code) {
  const pre = document.createElement("pre");
  pre.className = "codeview";
  if (state.monaco) {
    pre.innerHTML = await state.monaco.editor.colorize(code, "python", { tabSize: 4 });
  } else {
    pre.textContent = code;
  }
  return pre;
}

/* ---------- 题库 ---------- */
async function loadProblems() {
  const data = await api("/api/problems");
  state.categories = data.categories;
  state.problems = data.problems;
  state.catName = Object.fromEntries(data.categories.map((c) => [c.id, c.name]));
  renderHome();
  renderProgressMini();
}

function practiceList() {
  return [...state.problems].sort((a, b) => a.practice_rank - b.practice_rank);
}

function renderProgressMini() {
  const solved = state.problems.filter((p) => p.status === "solved").length;
  $("#progressMini").innerHTML = `已通过 <b>${solved}</b> / ${state.problems.length}`;
  const colors = ["var(--freq-must)", "var(--freq-often)", "var(--freq-rare)"];
  $("#freqProgress").innerHTML = ["必考", "常考", "偶尔考"].map((f, i) => {
    const all = state.problems.filter((p) => p.frequency === f);
    const done = all.filter((p) => p.status === "solved").length;
    const pct = all.length ? (100 * done) / all.length : 0;
    return `<div class="fp"><div class="lbl">${f}</div><div class="num">${done}<small> / ${all.length}</small></div>
      <div class="bar"><i style="width:${pct}%;background:${colors[i]}"></i></div></div>`;
  }).join("");
}

function renderHome() {
  const f = state.filter;
  const counts = {};
  state.problems.forEach((p) => (counts[p.category] = (counts[p.category] || 0) + 1));
  $("#catTabs").innerHTML =
    `<button data-cat="all" class="${f.cat === "all" ? "active" : ""}">全部<span class="cnt">${state.problems.length}</span></button>` +
    state.categories.map((c) =>
      `<button data-cat="${c.id}" class="${f.cat === c.id ? "active" : ""}">${esc(c.name)}<span class="cnt">${counts[c.id] || 0}</span></button>`
    ).join("");

  const q = f.q.trim().toLowerCase();
  let list = state.problems.filter((p) =>
    (f.cat === "all" || p.category === f.cat) &&
    (f.freq === "all" || p.frequency === f.freq) &&
    (f.status === "all" || p.status === f.status) &&
    (!q || [p.title, p.slug, p.points, ...(p.tags || [])].join(" ").toLowerCase().includes(q))
  );
  list = f.sort === "practice" ? list.sort((a, b) => a.practice_rank - b.practice_rank) : list.sort((a, b) => a.number - b.number);

  $("#ptbody").innerHTML = list.length ? list.map((p) => `
    <tr data-slug="${p.slug}">
      <td class="c-num">${f.sort === "practice" ? p.practice_rank : p.number}</td>
      <td class="c-status"><span class="st ${p.status}">${STATUS_TEXT[p.status]}</span></td>
      <td><div class="ptitle">${esc(p.title)}</div><div class="ppoints">${inlineCode(p.points)}</div></td>
      <td class="c-cat">${esc(CAT_SHORT[p.category] || p.category)}</td>
      <td class="c-freq"><span class="freq f${FREQ_RANK[p.frequency]}">${p.frequency}</span></td>
      <td class="c-best">${p.best ? `${p.best[0]} / ${p.best[1]}` : "—"}</td>
    </tr>`).join("") : `<tr><td colspan="6" class="empty">没有符合条件的题目</td></tr>`;
}

/* ---------- 路由 ---------- */
function showView(name) {
  $("#home").classList.toggle("hidden", name !== "home");
  $("#workspace").classList.toggle("hidden", name !== "workspace");
  if (name === "workspace" && state.editor) setTimeout(() => state.editor.layout(), 0);
}

async function route() {
  const m = location.pathname.slice(BASE.length).match(/^\/p\/([\w-]+)/);
  if (m) await openProblem(m[1], false);
  else { showView("home"); document.title = "Crucible 面试练习"; await loadProblems(); }
}

function navigate(path) {
  history.pushState({}, "", BASE + path);
  route();
}

/* ---------- 做题页 ---------- */
async function openProblem(slug, push = true) {
  if (push) { history.pushState({}, "", `${BASE}/p/${slug}`); }
  await flushDraft();
  let p;
  try { p = await api(`/api/problems/${slug}`); }
  catch (e) { toast(e.message); navigate("/"); return; }
  state.current = p;
  document.title = `${p.title} · Crucible`;
  showView("workspace");
  switchLeftTab("desc");
  renderDescription(p);
  $("#tab-solution").innerHTML = "";
  $("#tab-tests").innerHTML = "";
  $("#tab-subs").innerHTML = "";
  $("#noteArea").value = p.note || "";
  $("#ctab-result").innerHTML = `<div class="placeholder">点击“提交”运行全部单测。</div>`;
  $("#ctab-output").innerHTML = `<div class="placeholder">点击“执行代码”直接运行 solution.py（会进入 <code>if __name__ == "__main__"</code> 分支）。</div>`;
  await ensureEditor();
  state.editor.setValue(p.draft ?? p.template);
  state.editor.setScrollTop(0);
  $("#saveState").textContent = p.draft ? "已载入草稿" : "从零开始";
  if (!state.problems.length) loadProblems().catch(() => {});
}

function renderDescription(p) {
  const tags = (p.tags || []).map((t) => `<span class="chip">${esc(t)}</span>`).join("");
  const prog = p.progress || {};
  const statusChip = prog.status ? `<span class="chip st ${prog.status}">${STATUS_TEXT[prog.status]}</span>` : "";
  const el = $("#tab-desc");
  el.innerHTML = `
    <h2 class="ptitle-big">${p.number}. ${esc(p.title)}</h2>
    <div class="meta-row">
      <span class="chip freq-chip f${FREQ_RANK[p.frequency]}">${p.frequency}</span>
      <span class="chip">${esc(state.catName[p.category] || p.category)}</span>
      ${statusChip}${tags}
    </div>
    ${p.points ? `<details class="points-box"><summary>实现要点</summary>${inlineCode(p.points)}</details>` : ""}
    <div class="md">${renderMarkdown(p.statement)}</div>`;
  colorizeIn(el);
}

function switchLeftTab(tab) {
  $$("#leftTabs button").forEach((b) => b.classList.toggle("active", b.dataset.tab === tab));
  ["desc", "solution", "tests", "subs", "note"].forEach((t) => $(`#tab-${t}`).classList.toggle("hidden", t !== tab));
  const p = state.current;
  if (!p) return;
  if (tab === "solution" && !$("#tab-solution").innerHTML) renderSolutionGate();
  if (tab === "tests") loadTests();
  if (tab === "subs") loadSubs();
}

function renderSolutionGate() {
  const el = $("#tab-solution");
  if (!state.current.has_solution) { el.innerHTML = `<div class="reveal"><p>这道题还没有参考答案。</p></div>`; return; }
  el.innerHTML = `<div class="reveal"><p>先自己写一遍，卡住了再看。</p><button class="btn secondary" id="revealBtn">显示参考答案</button></div>`;
  $("#revealBtn").onclick = async () => {
    const { code } = await api(`/api/problems/${state.current.slug}/solution`);
    el.innerHTML = `<div class="sol-actions">
        <button class="btn secondary small" id="solCopy">复制</button>
        <button class="btn secondary small" id="solLoad">载入编辑器</button></div>`;
    el.appendChild(await codeBlock(code));
    $("#solCopy").onclick = () => navigator.clipboard.writeText(code).then(() => toast("已复制"));
    $("#solLoad").onclick = () => {
      if (confirm("用参考答案替换编辑器里的代码？当前代码会被覆盖。")) { state.editor.setValue(code); toast("已载入参考答案"); }
    };
  };
}

async function loadTests() {
  const el = $("#tab-tests");
  if (el.dataset.slug === state.current.slug && el.innerHTML) return;
  const { code } = await api(`/api/problems/${state.current.slug}/tests`);
  el.innerHTML = `<p class="placeholder" style="margin-top:0">提交时运行的单测。<code>from solution import ...</code> 导入的就是编辑器里的代码。</p>`;
  el.appendChild(await codeBlock(code));
  el.dataset.slug = state.current.slug;
}

function fmtTime(ts) {
  const d = new Date(ts * 1000);
  const pad = (n) => String(n).padStart(2, "0");
  return `${d.getMonth() + 1}-${pad(d.getDate())} ${pad(d.getHours())}:${pad(d.getMinutes())}`;
}
function verdictClass(v) { return v === "通过" ? "v-ok" : v === "未通过" || v === "运行中止" ? "v-bad" : "v-warn"; }

async function loadSubs() {
  const el = $("#tab-subs");
  const { submissions } = await api(`/api/problems/${state.current.slug}/submissions`);
  if (!submissions.length) { el.innerHTML = `<div class="placeholder">还没有提交记录。</div>`; return; }
  el.innerHTML = `<table class="subs-table"><thead><tr><th>时间</th><th>结果</th><th>用例</th><th>用时</th><th>峰值内存</th></tr></thead><tbody>
    ${submissions.map((s, i) => `<tr class="sub-row" data-i="${i}"><td>${fmtTime(s.time)}</td>
      <td class="${verdictClass(s.verdict)}">${s.verdict}</td><td>${s.passed} / ${s.total}</td>
      <td>${s.elapsed.toFixed(1)} 秒</td><td>${Math.round(s.peak_mem_mb)} MB</td></tr>`).join("")}
    </tbody></table><div id="subCode"></div>`;
  el.querySelectorAll(".sub-row").forEach((tr) => tr.onclick = async () => {
    const s = submissions[+tr.dataset.i];
    const box = $("#subCode");
    box.innerHTML = `<div class="sol-actions" style="margin-top:14px"><span class="lbl2">${fmtTime(s.time)} 提交的代码</span>
      <button class="btn secondary small" id="subLoad">载入编辑器</button></div>`;
    box.appendChild(await codeBlock(s.code));
    $("#subLoad").onclick = () => { if (confirm("用这次提交的代码替换编辑器内容？")) state.editor.setValue(s.code); };
  });
}

/* ---------- 编辑器 ---------- */
function ensureEditor() {
  if (state.editor) return Promise.resolve();
  return new Promise((resolve) => {
    window.MonacoEnvironment = {
      getWorkerUrl: () => `data:text/javascript;charset=utf-8,${encodeURIComponent(
        `self.MonacoEnvironment={baseUrl:'${MONACO_BASE}/'};importScripts('${MONACO_BASE}/vs/base/worker/workerMain.js');`)}`,
    };
    require.config({ paths: { vs: `${MONACO_BASE}/vs` } });
    require(["vs/editor/editor.main"], () => {
      state.monaco = monaco;
      state.editor = monaco.editor.create($("#editor"), {
        value: "",
        language: "python",
        theme: document.documentElement.dataset.theme === "dark" ? "vs-dark" : "vs",
        fontSize: state.fontSize,
        fontFamily: '"JetBrains Mono", "SF Mono", Menlo, Consolas, monospace',
        minimap: { enabled: false },
        automaticLayout: true,
        tabSize: 4,
        insertSpaces: true,
        scrollBeyondLastLine: false,
        renderWhitespace: "selection",
        bracketPairColorization: { enabled: true },
        padding: { top: 8 },
        unicodeHighlight: { ambiguousCharacters: false, invisibleCharacters: false },
      });
      state.editor.onDidChangeModelContent(() => scheduleSave());
      state.editor.addCommand(monaco.KeyMod.CtrlCmd | monaco.KeyCode.Enter, () => submit());
      state.editor.addCommand(monaco.KeyMod.CtrlCmd | monaco.KeyCode.Quote, () => runCode());
      state.editor.addCommand(monaco.KeyMod.CtrlCmd | monaco.KeyCode.KeyS, () => flushDraft(true));
      if (state.current) colorizeIn($("#tab-desc"));
      resolve();
    });
  });
}

function scheduleSave() {
  $("#saveState").textContent = "未保存";
  clearTimeout(state.saveTimer);
  state.saveTimer = setTimeout(() => flushDraft(), 1200);
}

async function flushDraft(explicit = false) {
  clearTimeout(state.saveTimer);
  state.saveTimer = null;
  if (!state.current || !state.editor) return;
  const code = state.editor.getValue();
  if (code === state.current.template && !state.current.draft && !explicit) return;
  try {
    await api(`/api/problems/${state.current.slug}/draft`, { method: "PUT", body: { code } });
    state.current.draft = code;
    $("#saveState").textContent = "草稿已保存";
  } catch (e) { $("#saveState").textContent = "保存失败：" + e.message; }
}

function setFont(delta) {
  state.fontSize = Math.max(10, Math.min(24, state.fontSize + delta));
  safeSet("crucible.font", state.fontSize);
  state.editor && state.editor.updateOptions({ fontSize: state.fontSize });
}

/* ---------- 执行和提交 ---------- */
function setBusy(busy, which) {
  state.busy = busy;
  $("#runBtn").disabled = busy;
  $("#submitBtn").disabled = busy;
  $("#runBtn").textContent = busy && which === "run" ? "执行中…" : "执行代码";
  $("#submitBtn").textContent = busy && which === "submit" ? "评测中…" : "提交";
}
function switchConsole(tab) {
  $$("#consoleTabs button").forEach((b) => b.classList.toggle("active", b.dataset.ctab === tab));
  $("#ctab-result").classList.toggle("hidden", tab !== "result");
  $("#ctab-output").classList.toggle("hidden", tab !== "output");
}

async function runCode() {
  if (state.busy || !state.current) return;
  setBusy(true, "run");
  switchConsole("output");
  const el = $("#ctab-output");
  el.innerHTML = `<div class="placeholder"><span class="spinner"></span>正在执行 solution.py …</div>`;
  try {
    const r = await api(`/api/problems/${state.current.slug}/run`, { method: "POST", body: { code: state.editor.getValue() } });
    state.current.draft = state.editor.getValue();
    $("#saveState").textContent = "草稿已保存";
    const cls = r.verdict === "运行完成" ? "ok" : "bad";
    el.innerHTML = `<div class="vline"><span class="verdict ${cls}">${r.verdict}</span>
      <span class="vstat">退出码 ${r.returncode} · 用时 ${r.elapsed.toFixed(2)} 秒 · 峰值内存 ${Math.round(r.peak_mem_mb)} MB</span></div>
      ${r.killed ? `<div class="outpre err">${esc(r.killed)}</div>` : ""}
      <div class="lbl2">标准输出</div><pre class="outpre">${esc(r.stdout) || '<span class="placeholder">（无输出）</span>'}</pre>
      ${r.stderr ? `<div class="lbl2">标准错误</div><pre class="outpre err">${esc(r.stderr)}</pre>` : ""}`;
  } catch (e) {
    el.innerHTML = `<div class="outpre err">${esc(e.message)}</div>`;
  } finally { setBusy(false); }
}

async function submit() {
  if (state.busy || !state.current) return;
  setBusy(true, "submit");
  switchConsole("result");
  const el = $("#ctab-result");
  el.innerHTML = `<div class="placeholder"><span class="spinner"></span>正在运行单测 …</div>`;
  const slug = state.current.slug;
  try {
    const r = await api(`/api/problems/${slug}/submit`, { method: "POST", body: { code: state.editor.getValue() } });
    state.current.draft = state.editor.getValue();
    $("#saveState").textContent = "草稿已保存";
    renderResult(r);
    if (r.verdict === "通过") { toast(`通过全部 ${r.total} 个用例`); }
    loadProblems().catch(() => {});
    if (!$("#tab-subs").classList.contains("hidden")) loadSubs();
    state.current.progress = { ...(state.current.progress || {}), status: r.verdict === "通过" ? "solved" : (state.current.progress?.status === "solved" ? "solved" : "attempted") };
  } catch (e) {
    el.innerHTML = `<div class="outpre err">${esc(e.message)}</div>`;
  } finally { setBusy(false); }
}

function renderResult(r) {
  const el = $("#ctab-result");
  const cls = r.verdict === "通过" ? "ok" : r.verdict === "编译错误" ? "warn" : "bad";
  let html = `<div class="vline"><span class="verdict ${cls}">${r.verdict}</span>
    <span class="vstat">${r.passed} / ${r.total} 个用例通过 · 用时 ${r.elapsed.toFixed(2)} 秒 · 峰值内存 ${Math.round(r.peak_mem_mb)} MB</span></div>`;
  if (r.killed) html += `<div class="outpre err">${esc(r.killed)}</div>`;
  if (r.collect_errors?.length) {
    html += `<div class="lbl2">导入或语法错误</div>` + r.collect_errors.map((e) => `<pre class="outpre err">${esc(e)}</pre>`).join("");
  }
  if (r.tests.length) {
    html += `<div class="cases">${r.tests.map((t, i) => `<button class="case ${t.status}" data-i="${i}">用例 ${i + 1}</button>`).join("")}</div><div class="casedetail" id="caseDetail"></div>`;
  }
  if (!r.tests.length && !r.collect_errors?.length && r.stderr) html += `<pre class="outpre err">${esc(r.stderr)}</pre>`;
  el.innerHTML = html;
  const show = (i) => {
    const t = r.tests[i];
    el.querySelectorAll(".case").forEach((b) => b.classList.toggle("active", +b.dataset.i === i));
    $("#caseDetail").innerHTML = `<div class="cname">${esc(t.name)} <span class="${t.status === "passed" ? "v-ok" : "v-bad"}">${t.status === "passed" ? "通过" : t.status === "error" ? "出错" : "未通过"}</span> <span class="vstat">${(t.duration * 1000).toFixed(0)} ms</span></div>
      ${t.doc ? `<div class="cdoc">${esc(t.doc)}</div>` : ""}
      ${t.message ? `<pre class="outpre err">${esc(t.message)}</pre>` : ""}
      ${t.stdout ? `<div class="lbl2">print 输出</div><pre class="outpre">${esc(t.stdout)}</pre>` : ""}`;
  };
  el.querySelectorAll(".case").forEach((b) => (b.onclick = () => show(+b.dataset.i)));
  if (r.tests.length) {
    const firstBad = r.tests.findIndex((t) => t.status !== "passed");
    show(firstBad >= 0 ? firstBad : 0);
  }
}

/* ---------- 分隔条 ---------- */
function makeSplitter(handle, onMove) {
  handle.addEventListener("mousedown", (e) => {
    e.preventDefault();
    handle.classList.add("drag");
    document.body.style.userSelect = "none";
    const move = (ev) => onMove(ev);
    const up = () => {
      handle.classList.remove("drag");
      document.body.style.userSelect = "";
      window.removeEventListener("mousemove", move);
      window.removeEventListener("mouseup", up);
      state.editor && state.editor.layout();
    };
    window.addEventListener("mousemove", move);
    window.addEventListener("mouseup", up);
  });
}

/* ---------- 主机状态 ---------- */
async function refreshHost() {
  try {
    const h = await api("/api/host");
    $("#hostStat").textContent = h.label || `内存可用 ${h.mem_available_gb} GB · 磁盘剩余 ${h.disk_free_gb} GB`;
  } catch {}
}

/* ---------- 绑定 ---------- */
function bind() {
  $$("[data-nav=home]").forEach((b) => b.addEventListener("click", (e) => { e.preventDefault(); flushDraft(); navigate("/"); }));
  $("#catTabs").addEventListener("click", (e) => {
    const b = e.target.closest("button[data-cat]");
    if (b) { state.filter.cat = b.dataset.cat; renderHome(); }
  });
  $("#search").addEventListener("input", (e) => { state.filter.q = e.target.value; renderHome(); });
  $("#freqFilter").addEventListener("change", (e) => { state.filter.freq = e.target.value; renderHome(); });
  $("#statusFilter").addEventListener("change", (e) => { state.filter.status = e.target.value; renderHome(); });
  $("#sortSel").addEventListener("change", (e) => { state.filter.sort = e.target.value; safeSet("crucible.sort", e.target.value); renderHome(); });
  $("#ptbody").addEventListener("click", (e) => {
    const tr = e.target.closest("tr[data-slug]");
    if (tr) openProblem(tr.dataset.slug);
  });
  $("#leftTabs").addEventListener("click", (e) => { const b = e.target.closest("button[data-tab]"); if (b) switchLeftTab(b.dataset.tab); });
  $("#consoleTabs").addEventListener("click", (e) => { const b = e.target.closest("button[data-ctab]"); if (b) switchConsole(b.dataset.ctab); });
  $("#runBtn").onclick = runCode;
  $("#submitBtn").onclick = submit;
  $("#resetBtn").onclick = () => {
    if (!state.current) return;
    if (confirm("恢复为初始模板？当前代码会被覆盖（提交记录里的历史代码保留）。")) state.editor.setValue(state.current.template);
  };
  $("#fontUp").onclick = () => setFont(1);
  $("#fontDown").onclick = () => setFont(-1);
  $("#themeBtn").onclick = () => applyTheme(document.documentElement.dataset.theme === "dark" ? "light" : "dark");

  const step = (d) => {
    const list = practiceList();
    if (!list.length) return;
    const i = state.current ? list.findIndex((p) => p.slug === state.current.slug) : -1;
    const next = list[(i + d + list.length) % list.length];
    openProblem(next.slug);
  };
  $("#prevBtn").onclick = () => step(-1);
  $("#nextBtn").onclick = () => step(1);
  $("#randomBtn").onclick = () => {
    const pool = state.problems.filter((p) => p.status !== "solved");
    const list = pool.length ? pool : state.problems;
    if (list.length) openProblem(list[Math.floor(Math.random() * list.length)].slug);
  };


  $("#noteArea").addEventListener("input", () => {
    clearTimeout(state.noteTimer);
    const slug = state.current?.slug;
    const text = $("#noteArea").value;
    state.noteTimer = setTimeout(() => slug && api(`/api/problems/${slug}/note`, { method: "PUT", body: { text } }).catch(() => {}), 800);
  });

  makeSplitter($("#splitV"), (ev) => {
    const ws = $("#workspace").getBoundingClientRect();
    const pct = Math.min(75, Math.max(20, ((ev.clientX - ws.left) / ws.width) * 100));
    $("#leftPane").style.width = pct + "%";
  });
  makeSplitter($("#splitH"), (ev) => {
    const rp = $("#rightPane").getBoundingClientRect();
    const h = Math.min(rp.height - 120, Math.max(44, rp.bottom - ev.clientY));
    $("#console").style.height = h + "px";
  });

  window.addEventListener("popstate", route);
  window.addEventListener("beforeunload", () => {
    if (state.saveTimer && state.current && state.editor) {
      if (window.crucibleStaticApi) { api(`/api/problems/${state.current.slug}/draft`, { method: "PUT", body: { code: state.editor.getValue() } }); return; }
      navigator.sendBeacon && fetch(`/api/problems/${state.current.slug}/draft`, {
        method: "PUT", keepalive: true, headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ code: state.editor.getValue() }),
      });
    }
  });
}

(async function init() {
  applyTheme(safeGet("crucible.theme") || "light");
  state.filter.sort = safeGet("crucible.sort") || "practice";
  $("#sortSel").value = state.filter.sort;
  bind();
  refreshHost();
  setInterval(refreshHost, 15000);
  await loadProblems().catch((e) => toast("加载题库失败：" + e.message));
  await route();
})();
