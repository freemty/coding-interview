# Coding Interview

仿 LeetCode 的 Research Scientist / Research Engineer 面试 coding 题练习网站，覆盖 LLM（PyTorch）、机器人与具身（NumPy / PyTorch）、经典机器学习（NumPy）和算法题。

在线版：https://freemty.github.io/coding-interview/

基于 Yi Sun 的 [Crucible](https://crucible.yi-sun.dev) 修改：新增机器人与具身、经典机器学习两类题，删去推理和解码类，加了可部署到 GitHub Pages 的网页版。

## 两种用法

| | 网页版（GitHub Pages） | 本机版（FastAPI） |
|---|---|---|
| 地址 | https://freemty.github.io/coding-interview/ | http://127.0.0.1:8765 |
| 执行代码 | 浏览器里的 Pyodide（WebAssembly） | 本机子进程，macOS 上在 sandbox 里执行 |
| 能判题的题 | 不依赖 PyTorch 的题（NumPy 和纯 Python） | 全部 |
| 草稿、笔记、提交记录 | 存在浏览器 localStorage | 存在 `data/` |

网页版第一次判题要下载 Pyodide、numpy 和 pytest（约 20 MB），之后浏览器会缓存。依赖 PyTorch 的题在网页版里可以看题面、单测和参考答案，提交时会提示到本机版判题。

## 本机版

```bash
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python numpy torch fastapi "uvicorn[standard]" pytest psutil
./run.sh
```

浏览器打开 http://127.0.0.1:8765 。端口和监听地址可用 `PORT=9000 HOST=0.0.0.0 ./run.sh` 修改。

用 launchd 常驻运行（macOS）：

```bash
./deploy/local_sync.sh                              # 同步到 ~/code/projects/crucible-host，只监听 127.0.0.1
CRUCIBLE_BIND=<本机 Tailscale IP> ./deploy/local_sync.sh   # 让同一 tailnet 的设备也能访问
```

## 用法

- 题库页：按类别、频率、状态筛选，默认按练习顺序排列（必考、常考、偶尔考）。
- 做题页：左侧是题目描述、参考答案（点击后显示）、单测代码、提交记录、笔记；右侧是编辑器和控制台。
- “执行代码”（Ctrl/Cmd + '）直接运行 `solution.py`，进入 `if __name__ == "__main__"` 分支，看 print 输出。
- “提交”（Ctrl/Cmd + Enter）运行该题全部单测，逐个用例显示结果、docstring 说明和报错。

## 目录

```
problems/<slug>/          题面 statement.md、元信息 meta.json、初始模板 template.py、单测 test_solution.py
solutions/<slug>.py       参考答案
server/                   FastAPI 后端和执行器（本机版）
web/                      前端；static-api.js 和 pyodide-worker.js 只在网页版里用
scripts/check.py          题库校验：参考答案全部通过，空白模板不能全部通过
scripts/build_static.py   构建网页版到 _site/
deploy/                   本机 launchd 配置
FORMAT.md                 题目格式，新增题目照此编写
```

## 本机执行环境

每次执行在独立临时目录里起子进程，CPU 上运行。限制可用环境变量调整：

| 变量 | 默认值 | 含义 |
|---|---|---|
| `CRUCIBLE_TIMEOUT` | 90 | 单次执行超时秒数（题目 meta.json 的 `timeout` 优先） |
| `CRUCIBLE_MEM_LIMIT_GB` | 6 | 子进程树内存上限，超过即终止 |
| `CRUCIBLE_MIN_FREE_MEM_GB` | 3 | 主机可用内存低于此值时等待，低于一半时终止正在运行的子进程 |
| `CRUCIBLE_MIN_FREE_DISK_GB` | 0 | 磁盘剩余低于此值时拒绝执行（0 表示不检查） |
| `CRUCIBLE_PARALLEL` | 2 | 同时执行的子进程数 |
| `CRUCIBLE_SANDBOX` | 1 | macOS 上用 sandbox-exec 执行，设为 0 关闭 |

## 校验和构建

```bash
.venv/bin/python scripts/check.py                  # 全部题目
.venv/bin/python scripts/check.py --category robotics
python3 scripts/build_static.py --base "" --out _site && python3 -m http.server -d _site 8000   # 本地预览网页版
```

推到 `main` 后，`.github/workflows/pages.yml` 自动构建网页版并发布到 GitHub Pages。

写给网页版的题要注意：Pyodide 是 wasm32，`np.intp` 是 32 位，往 `np.repeat` 等函数传 int64 的次数数组会报错；递归很深的数据结构可能让 Pyodide 栈溢出。
