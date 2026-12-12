#!/usr/bin/env bash
# 启动 Crucible：http://127.0.0.1:8765
cd "$(dirname "$0")"
exec .venv/bin/uvicorn server.app:app --host "${HOST:-127.0.0.1}" --port "${PORT:-8765}" "$@"
