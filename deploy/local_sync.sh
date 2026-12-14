#!/usr/bin/env bash
# 把仓库代码同步到本机托管目录并用 launchd 常驻运行（可选）。
# 托管目录和开发目录分开：开发时改代码不会影响正在运行的服务；~/Downloads 等受 macOS 隐私保护的目录里 launchd 也无法运行。
set -euo pipefail
SRC="$(cd "$(dirname "$0")/.." && pwd)"
DST="${CRUCIBLE_HOST_DIR:-$HOME/code/projects/crucible-host}"
BIND="${CRUCIBLE_BIND:-127.0.0.1}"   # 只给 tailnet 访问时设成本机的 Tailscale IP
CORS="${CRUCIBLE_CORS_ORIGINS:-}"     # 给网页版当判题后端时设成 https://freemty.github.io
mkdir -p "$DST"
rsync -a --delete --exclude .venv --exclude data --exclude __pycache__ --exclude .pytest_cache --exclude .git "$SRC/" "$DST/"
if [ ! -x "$DST/.venv/bin/python" ]; then
  uv venv -q --python 3.12 "$DST/.venv"
  uv pip install -q --python "$DST/.venv/bin/python" numpy torch fastapi "uvicorn[standard]" pytest psutil
fi
mkdir -p "$DST/data"
sed -e "s#__CRUCIBLE_DIR__#$DST#g" -e "s#__CRUCIBLE_BIND__#$BIND#g" -e "s#__CRUCIBLE_CORS__#$CORS#g" "$SRC/deploy/com.freemty.crucible.server.plist" > "$HOME/Library/LaunchAgents/com.freemty.crucible.server.plist"
# 先卸载再加载，plist 里的路径和监听地址改了也会生效。
# bootout 是异步的，旧服务没卸载完就 bootstrap 会报 "5: Input/output error"，所以等它真正消失。
JOB="gui/$(id -u)/com.freemty.crucible.server"
launchctl bootout "$JOB" 2>/dev/null || true
for _ in $(seq 1 50); do
  launchctl print "$JOB" >/dev/null 2>&1 || break
  sleep 0.2
done
launchctl bootstrap "gui/$(id -u)" "$HOME/Library/LaunchAgents/com.freemty.crucible.server.plist"
echo "已同步到 $DST 并重启 com.freemty.crucible.server"
