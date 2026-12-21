#!/usr/bin/env bash
# THE FIRELINE — Production-grade local startup script (detached backend + frontend)
# Starts services so they survive terminal closure, prevents duplicate instances,
# logs cleanly to artifacts/logs/, and never prints secret values from .env.

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "${PROJECT_DIR}"

API_HOST="${FIRELINE_API_HOST:-127.0.0.1}"
API_PORT="${FIRELINE_API_PORT:-8000}"
UI_HOST="${FIRELINE_UI_HOST:-127.0.0.1}"
UI_PORT="${FIRELINE_UI_PORT:-8080}"

VENV_PY="${PROJECT_DIR}/.venv/bin/python3"
# Windows (Git Bash) virtualenvs put the interpreter under Scripts/.
[[ -x "${VENV_PY}" ]] || VENV_PY="${PROJECT_DIR}/.venv/Scripts/python.exe"
PID_DIR="${PROJECT_DIR}/artifacts/run"
LOG_DIR="${PROJECT_DIR}/artifacts/logs"
API_PID_FILE="${PID_DIR}/backend.pid"
UI_PID_FILE="${PID_DIR}/frontend.pid"
API_LOG="${LOG_DIR}/backend.log"
UI_LOG="${LOG_DIR}/frontend.log"

mkdir -p "${PID_DIR}" "${LOG_DIR}"

if [[ ! -x "${VENV_PY}" ]]; then
  echo "ERROR: Virtual environment not ready at ${PROJECT_DIR}/.venv" >&2
  echo "Run: python3 -m venv .venv && .venv/bin/pip install -r requirements.txt" >&2
  exit 1
fi

if ! "${VENV_PY}" -c "import numpy, fastapi, uvicorn, pydantic" >/dev/null 2>&1; then
  echo "ERROR: Missing required packages in .venv. Run: .venv/bin/pip install -r requirements.txt" >&2
  exit 1
fi

# Prevent duplicate instances tracked by PID files.
is_pid_running() {
  local pid_file="$1"
  [[ -f "${pid_file}" ]] || return 1
  local pid
  pid="$(cat "${pid_file}" 2>/dev/null || true)"
  [[ "${pid}" =~ ^[0-9]+$ ]] && kill -0 "${pid}" 2>/dev/null
}

if is_pid_running "${API_PID_FILE}" || is_pid_running "${UI_PID_FILE}"; then
  echo "ERROR: THE FIRELINE appears to be already running. Run ./scripts/stop.sh first." >&2
  exit 2
fi

# Remove stale PID files.
rm -f "${API_PID_FILE}" "${UI_PID_FILE}"

# Safely load .env without printing secrets.
if [[ -f "${PROJECT_DIR}/.env" ]]; then
  set -a
  # shellcheck disable=SC1091
  source "${PROJECT_DIR}/.env"
  set +a
  if [[ -n "${NASA_FIRMS_MAP_KEY:-}" ]]; then
    echo "[start] NASA_FIRMS_MAP_KEY detected in .env (value hidden)."
  else
    echo "[start] .env found; NASA_FIRMS_MAP_KEY is unset (satellite feed will report NOT CONFIGURED)."
  fi
else
  echo "[start] No .env found (satellite feed will report NOT CONFIGURED)."
fi

check_port_free() {
  local host="$1" port="$2" label="$3"
  if ! "${VENV_PY}" - "${host}" "${port}" <<'PY'
import socket, sys
s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
s.settimeout(0.5)
try:
    s.connect((sys.argv[1], int(sys.argv[2])))
    sys.exit(1)
except OSError:
    sys.exit(0)
finally:
    s.close()
PY
  then
    echo "ERROR: ${label} port ${host}:${port} is already in use." >&2
    return 1
  fi
}

check_port_free "${API_HOST}" "${API_PORT}" "Backend API" || exit 3
check_port_free "${UI_HOST}" "${UI_PORT}" "Frontend UI" || exit 3

# Launch detached processes surviving terminal exit.
DETACH_CMD="nohup"
if command -v setsid >/dev/null 2>&1; then
  DETACH_CMD="setsid nohup"
fi

${DETACH_CMD} "${VENV_PY}" -m uvicorn fireline.api:app \
  --host "${API_HOST}" \
  --port "${API_PORT}" \
  >>"${API_LOG}" 2>&1 < /dev/null &
API_PID=$!
echo "${API_PID}" > "${API_PID_FILE}"

# React dashboard (needs Bun + `bun install` in frontend/); otherwise the legacy static page.
if command -v bun >/dev/null 2>&1 && [[ -d "${PROJECT_DIR}/frontend/node_modules" ]]; then
  echo "[start] UI: React dashboard (Bun)."
  (
    cd "${PROJECT_DIR}/frontend"
    HOST="${UI_HOST}" PORT="${UI_PORT}" API_BASE_URL="http://${API_HOST}:${API_PORT}" \
      exec ${DETACH_CMD} bun src/index.ts >>"${UI_LOG}" 2>&1 < /dev/null
  ) &
else
  echo "[start] UI: legacy static dashboard (install Bun and run 'bun install' in frontend/ for the React app)."
  ${DETACH_CMD} "${VENV_PY}" -m http.server "${UI_PORT}" \
  --bind "${UI_HOST}" \
  --directory "${PROJECT_DIR}/frontend" \
  >>"${UI_LOG}" 2>&1 < /dev/null &
fi
UI_PID=$!
echo "${UI_PID}" > "${UI_PID_FILE}"

wait_for_http() {
  local url="$1" label="$2"
  for ((i = 1; i <= 40; i++)); do
    if "${VENV_PY}" - "${url}" <<'PY'
import sys, urllib.request
try:
    with urllib.request.urlopen(sys.argv[1], timeout=1.5) as resp:
        sys.exit(0 if 200 <= resp.status < 400 else 1)
except Exception:
    sys.exit(1)
PY
    then
      echo "[start] ${label} OK: ${url}"
      return 0
    fi
    sleep 0.25
  done
  echo "ERROR: ${label} failed readiness check: ${url}" >&2
  return 1
}

fail_cleanup() {
  "${SCRIPT_DIR}/stop.sh" >/dev/null 2>&1 || true
  exit 4
}

wait_for_http "http://${API_HOST}:${API_PORT}/api/health" "Backend health" || fail_cleanup
wait_for_http "http://${API_HOST}:${API_PORT}/api/satellite/status" "Satellite status" || fail_cleanup
wait_for_http "http://${API_HOST}:${API_PORT}/api/weather/status" "Weather status" || fail_cleanup
wait_for_http "http://${UI_HOST}:${UI_PORT}/" "Frontend UI" || fail_cleanup

echo "[start] THE FIRELINE started successfully."
echo "[start] Dashboard:   http://${UI_HOST}:${UI_PORT}"
echo "[start] Backend API: http://${API_HOST}:${API_PORT} (docs: /docs)"
echo "[start] Logs:        ${API_LOG} | ${UI_LOG}"
echo "[start] Stop with:   ./scripts/stop.sh"
