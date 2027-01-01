#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

ACTIVE_CHILD_PID=""

kill_process_tree() {
  local pid="$1"
  local sig="$2"
  local child
  for child in $(pgrep -P "$pid" 2>/dev/null || true); do
    kill_process_tree "$child" "$sig"
  done
  kill "-$sig" "$pid" 2>/dev/null || true
}

cleanup_active_child() {
  if [ -n "$ACTIVE_CHILD_PID" ] && kill -0 "$ACTIVE_CHILD_PID" 2>/dev/null; then
    kill_process_tree "$ACTIVE_CHILD_PID" TERM
    sleep 1
    kill_process_tree "$ACTIVE_CHILD_PID" KILL
  fi
  ACTIVE_CHILD_PID=""
}

trap 'cleanup_active_child; exit 130' INT
trap 'cleanup_active_child; exit 143' TERM
trap 'cleanup_active_child; exit 129' HUP
trap 'cleanup_active_child' EXIT

if [ ! -d "frontend/node_modules" ] || [ ! -x "frontend/node_modules/.bin/vitest" ]; then
  echo "[gates] frontend/node_modules missing; running npm ci --prefer-offline..."
  npm --prefix frontend ci --prefer-offline
fi

UV_SYNC_EXTRA_ARGS=()
if [ "$(uname -s)" = "Darwin" ]; then
  UV_SYNC_EXTRA_ARGS=(--extra macos)
fi
echo "[gates] syncing backend dependencies (uv sync --frozen ${UV_SYNC_EXTRA_ARGS[*]})..."
uv sync --frozen "${UV_SYNC_EXTRA_ARGS[@]}" --offline 2>/dev/null || uv sync --frozen "${UV_SYNC_EXTRA_ARGS[@]}"

echo "[gates] 1/5 vue-tsc typecheck (frontend)"
npm --prefix frontend run typecheck

echo "[gates] 2/5 vitest (frontend)"
npm --prefix frontend test

echo "[gates] 3/5 vite build (frontend)"
npm --prefix frontend run build

echo "[gates] 4/5 ruff check (backend + tests)"
uv run ruff check backend tests

PYTEST_WORKERS="${PYTEST_WORKERS:-4}"
echo "[gates] 5/5 pytest (backend, parallel, workers=${PYTEST_WORKERS})"
uv run pytest -n "$PYTEST_WORKERS" --dist loadscope &
ACTIVE_CHILD_PID=$!
wait "$ACTIVE_CHILD_PID"
ACTIVE_CHILD_PID=""

echo "[gates] All frontend & backend gates passed."
