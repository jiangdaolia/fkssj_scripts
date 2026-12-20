#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

if [ ! -d "frontend/node_modules" ] || [ ! -x "frontend/node_modules/.bin/vitest" ]; then
  echo "[gates] frontend/node_modules missing; running npm ci --prefer-offline..."
  npm --prefix frontend ci --prefer-offline
fi

echo "[gates] 1/5 vue-tsc typecheck (frontend)"
npm --prefix frontend run typecheck

echo "[gates] 2/5 vitest (frontend)"
npm --prefix frontend test

echo "[gates] 3/5 vite build (frontend)"
npm --prefix frontend run build

echo "[gates] syncing backend dependencies (uv sync --frozen)..."
uv sync --frozen --offline 2>/dev/null || uv sync --frozen

echo "[gates] 4/5 ruff check (backend + tests)"
uv run ruff check backend tests

echo "[gates] 5/5 pytest (backend, parallel)"
uv run pytest -n auto --dist loadscope

echo "[gates] All frontend & backend gates passed."
