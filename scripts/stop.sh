#!/usr/bin/env bash
# THE FIRELINE — Clean shutdown script for background backend & frontend processes

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
PID_DIR="${PROJECT_DIR}/artifacts/run"

stop_pid_file() {
  local name="$1"
  local pid_file="${PID_DIR}/${name}.pid"
  if [[ ! -f "${pid_file}" ]]; then
    echo "[stop] ${name}: not running (no PID file)."
    return 0
  fi
  local pid
  pid="$(cat "${pid_file}" 2>/dev/null || true)"
  if [[ ! "${pid}" =~ ^[0-9]+$ ]]; then
    rm -f "${pid_file}"
    echo "[stop] ${name}: removed invalid PID file."
    return 0
  fi
  if kill -0 "${pid}" 2>/dev/null; then
    kill "${pid}" 2>/dev/null || true
    for ((i = 1; i <= 25; i++)); do
      kill -0 "${pid}" 2>/dev/null || break
      sleep 0.2
    done
    if kill -0 "${pid}" 2>/dev/null; then
      kill -9 "${pid}" 2>/dev/null || true
    fi
    echo "[stop] ${name} (pid ${pid}) stopped."
  else
    echo "[stop] ${name} (pid ${pid}) was already stopped."
  fi
  rm -f "${pid_file}"
}

stop_pid_file "frontend"
stop_pid_file "backend"
