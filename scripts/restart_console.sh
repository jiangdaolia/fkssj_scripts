#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
HOST="${HOST:-127.0.0.1}"
PORT="${PORT:-8000}"
LOG_FILE="${LOG_FILE:-$ROOT/.local/console.log}"
CUSTOM_VENV_DIR="${VENV_DIR:-}"
VENV_DIR="${VENV_DIR:-$ROOT/.venv}"
if [[ "$HOST" == "0.0.0.0" || "$HOST" == "::" ]]; then
  HEALTH_HOST="127.0.0.1"
else
  HEALTH_HOST="$HOST"
fi

CHECK_ONLY=0
if [[ "${1:-}" == "--check-only" ]]; then
  CHECK_ONLY=1
elif [[ -n "${1:-}" ]]; then
  echo "错误: 不支持的参数 '$1'（仅支持 --check-only）" >&2
  exit 2
fi

if [[ -x "$VENV_DIR/bin/python" ]]; then
  PYTHON_BIN="$VENV_DIR/bin/python"
elif [[ -n "$CUSTOM_VENV_DIR" ]]; then
  echo "错误: 指定的 VENV_DIR 不包含可执行 python：$VENV_DIR/bin/python" >&2
  exit 1
else
  PYTHON_BIN="python3"
fi

if [[ -x "$VENV_DIR/bin/uvicorn" ]]; then
  UVICORN_CMD=("$VENV_DIR/bin/uvicorn")
else
  UVICORN_CMD=("$PYTHON_BIN" -m uvicorn)
fi

raw_listeners="$(lsof -tiTCP:"$PORT" -sTCP:LISTEN 2>/dev/null || true)"
listener_pids=()
if [[ -n "$raw_listeners" ]]; then
  while IFS= read -r pid; do
    if [[ -n "$pid" ]]; then
      listener_pids+=("$pid")
    fi
  done <<< "$raw_listeners"
fi

if (( CHECK_ONLY )); then
  if (( ${#listener_pids[@]} == 0 )); then
    echo "监听进程: 无"
  else
    echo "监听进程: ${listener_pids[*]}"
    for pid in "${listener_pids[@]}"; do
      cmd="$(ps -p "$pid" -o command= 2>/dev/null || true)"
      echo "  - PID $pid: ${cmd:-<已退出>}"
    done
  fi
  if health_json="$(curl -fsS "http://$HEALTH_HOST:$PORT/api/health" 2>/dev/null)"; then
    echo "健康检查: $health_json"
  else
    echo "健康检查: http://$HEALTH_HOST:$PORT/api/health 不可达"
  fi
  exit 0
fi

target_pids=()
foreign_pids=()

if (( ${#listener_pids[@]} > 0 )); then
  for pid in "${listener_pids[@]}"; do
    cmd="$(ps -p "$pid" -o command= 2>/dev/null || true)"
    if [[ -z "$cmd" ]]; then
      if ! kill -0 "$pid" 2>/dev/null; then
        continue
      fi
      foreign_pids+=("$pid")
      continue
    fi
    if [[ "$cmd" == *"uvicorn"* && "$cmd" == *"backend.app:app"* ]]; then
      target_pids+=("$pid")
    else
      foreign_pids+=("$pid")
    fi
  done
fi

if (( ${#foreign_pids[@]} > 0 )); then
  echo "错误: 端口 $PORT 被非本控制台进程占用，已取消重启以免误杀无关服务：" >&2
  for pid in "${foreign_pids[@]}"; do
    cmd="$(ps -p "$pid" -o command= 2>/dev/null || true)"
    echo "  - PID $pid: ${cmd:-<未知命令>}" >&2
  done
  echo "请手动排查上述进程，或通过 PORT=<其他端口> 指定新端口后重试。" >&2
  exit 1
fi

if (( ${#target_pids[@]} > 0 )); then
  for pid in "${target_pids[@]}"; do
    kill -TERM "$pid" 2>/dev/null || true
  done

  for _ in $(seq 1 10); do
    still_alive=0
    for pid in "${target_pids[@]}"; do
      if kill -0 "$pid" 2>/dev/null; then
        still_alive=1
        break
      fi
    done
    if (( still_alive == 0 )); then
      break
    fi
    sleep 1
  done

  killed_any=0
  for pid in "${target_pids[@]}"; do
    if kill -0 "$pid" 2>/dev/null; then
      kill -KILL "$pid" 2>/dev/null || true
      killed_any=1
    fi
  done
  if (( killed_any == 1 )); then
    sleep 1
  fi
fi

mkdir -p "$(dirname "$LOG_FILE")"
cd "$ROOT"
nohup "${UVICORN_CMD[@]}" backend.app:app --host "$HOST" --port "$PORT" >>"$LOG_FILE" 2>&1 </dev/null &
new_pid=$!

for _ in $(seq 1 15); do
  if ! kill -0 "$new_pid" 2>/dev/null; then
    echo "错误: 新启动的后端进程 (PID $new_pid) 已提前退出，最近日志如下：" >&2
    tail -n 60 "$LOG_FILE" >&2 || true
    exit 1
  fi

  health_json="$(curl -fsS "http://$HEALTH_HOST:$PORT/api/health" 2>/dev/null || true)"
  if [[ -n "$health_json" ]]; then
    if printf '%s' "$health_json" | "$PYTHON_BIN" -c '
import json
import sys

payload = json.load(sys.stdin)
runtime = payload.get("data", {}).get("runtime", {})
sys.exit(0 if runtime.get("stale") is False else 1)
' 2>/dev/null; then
      echo "托管控制台已就绪"
      echo "PID: $new_pid"
      echo "地址: http://$HOST:$PORT"
      echo "日志: $LOG_FILE"
      exit 0
    fi
  fi
  sleep 1
done

echo "错误: 等待 http://$HEALTH_HOST:$PORT/api/health 返回 stale=false 超时，最近日志如下：" >&2
tail -n 60 "$LOG_FILE" >&2 || true
exit 1
