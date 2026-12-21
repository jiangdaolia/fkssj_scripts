#!/usr/bin/env bash
set -euo pipefail

# macOS 虚拟机内一键初始化与启动托管控制台脚本。
# 适用于通过 UTM VirtioFS 共享宿主机代码目录、VM 本地独立维护 venv 与 SQLite 的部署方式。

REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
VM_DATA_DIR="${VM_DATA_DIR:-$HOME/fkssj-data}"
VM_VENV_DIR="${VM_VENV_DIR:-$HOME/fkssj-venv}"
HOST="${HOST:-0.0.0.0}"
PORT="${PORT:-8000}"

echo "[vm-bootstrap] 仓库目录: $REPO_DIR"
echo "[vm-bootstrap] VM 数据目录: $VM_DATA_DIR"
echo "[vm-bootstrap] VM 虚拟环境: $VM_VENV_DIR"

mkdir -p "$VM_DATA_DIR"

# 1. 首次迁移宿主机已有数据库、词典覆盖与工厂进度缓存（仅当 VM 本地不存在时拷贝，避免覆盖 VM 内新数据）
if [[ ! -f "$VM_DATA_DIR/console.db" && -f "$REPO_DIR/data/console.db" ]]; then
  cp "$REPO_DIR/data/console.db" "$VM_DATA_DIR/console.db"
  echo "[vm-bootstrap] 已首次迁移 console.db -> $VM_DATA_DIR/console.db"
fi
if [[ ! -f "$VM_DATA_DIR/options-overrides.json" && -f "$REPO_DIR/data/options-overrides.json" ]]; then
  cp "$REPO_DIR/data/options-overrides.json" "$VM_DATA_DIR/options-overrides.json"
  echo "[vm-bootstrap] 已首次迁移 options-overrides.json -> $VM_DATA_DIR/options-overrides.json"
fi
if [[ -d "$REPO_DIR/data/runtime_cache" ]]; then
  mkdir -p "$VM_DATA_DIR/runtime_cache"
  migrated_cache=0
  for src_file in "$REPO_DIR"/data/runtime_cache/*.json; do
    [[ -f "$src_file" ]] || continue
    dst_file="$VM_DATA_DIR/runtime_cache/$(basename "$src_file")"
    if [[ ! -f "$dst_file" ]]; then
      cp "$src_file" "$dst_file"
      migrated_cache=$((migrated_cache + 1))
    fi
  done
  if (( migrated_cache > 0 )); then
    echo "[vm-bootstrap] 已首次迁移 $migrated_cache 份工厂进度缓存 -> $VM_DATA_DIR/runtime_cache/"
  fi
fi

# 2. 确保 uv 可用
if ! command -v uv >/dev/null 2>&1; then
  if command -v brew >/dev/null 2>&1; then
    echo "[vm-bootstrap] 未检测到 uv，正在通过 Homebrew 安装..."
    brew install uv
  else
    echo "[vm-bootstrap] 未检测到 uv，正在通过官方安装脚本安装..."
    curl -LsSf https://astral.sh/uv/install.sh | sh
    export PATH="$HOME/.local/bin:$PATH"
  fi
fi

# 3. 在 VM 本地同步独立虚拟环境（不共用宿主机 .venv，强制带上 macos 视觉依赖组）
echo "[vm-bootstrap] 正在同步 VM 本地 Python 依赖（含 macos 视觉依赖组）..."
UV_PROJECT_ENVIRONMENT="$VM_VENV_DIR" uv sync --project "$REPO_DIR" --frozen --extra macos

# 4. 启动/重启托管控制台并监听局域网
HOST="$HOST" \
PORT="$PORT" \
VENV_DIR="$VM_VENV_DIR" \
FKSSJ_CONSOLE_DB_PATH="$VM_DATA_DIR/console.db" \
LOG_FILE="$VM_DATA_DIR/console.log" \
"$REPO_DIR/scripts/restart_console.sh"

vm_ip="$(ipconfig getifaddr en0 2>/dev/null || ipconfig getifaddr en1 2>/dev/null || true)"
echo ""
if [[ -n "$vm_ip" ]]; then
  echo "[vm-bootstrap] 请在宿主机浏览器打开: http://$vm_ip:$PORT"
else
  echo "[vm-bootstrap] 服务已就绪，请运行 ipconfig getifaddr en0 查询 VM IP 后访问 http://<vm-ip>:$PORT"
fi
