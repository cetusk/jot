#!/usr/bin/env bash
# scripts/run_os_demo.sh -- One-command launcher for jot OS + Zero-API-Key Subscription AI Bridge (Linux)
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PORT="${PORT:-8780}"
BRIDGE_PORT="${BRIDGE_PORT:-11435}"
NO_BRIDGE="${NO_BRIDGE:-0}"
PURE="${ROOT}/bin/pure"
WEB="${ROOT}/bin/web"

[[ -x "${PURE}/jotos" ]] || { echo "Missing ${PURE}/jotos. Run: bash scripts/bootstrap_pure.sh" >&2; exit 1; }
if [[ ! -f "${WEB}/jot_os_desk.wasm" ]]; then
    bash "${ROOT}/scripts/build_os_web.sh" --tools-dir "${PURE}" --out-dir "${WEB}"
else
    cp -f "${ROOT}/web/"* "${WEB}/"
fi
if [[ -x "${PURE}/jotbuild" && "${ROOT}/tools/jotos.jots" -nt "${PURE}/jotos" ]]; then
    echo "[jot-os] Rebuilding jotos from pure .jots sources..."
    "${PURE}/jotbuild" "${ROOT}/tools/jotos.jots" --format elf-exe -o "${PURE}/jotos" --net-loopback-only >/dev/null
fi
if [[ "${NO_BRIDGE}" != "1" && -x "${PURE}/jotbuild" ]]; then
    if [[ ! -x "${PURE}/jotbridge" || "${ROOT}/tools/jotbridge.jots" -nt "${PURE}/jotbridge" || "${ROOT}/tools/bridge/jb_util.jots" -nt "${PURE}/jotbridge" ]]; then
        echo "[jot-os] Rebuilding jotbridge from pure .jots sources..."
        "${PURE}/jotbuild" "${ROOT}/tools/jotbridge.jots" --format elf-exe -o "${PURE}/jotbridge" >/dev/null
    fi
fi

BRIDGE_PID=""
cleanup() {
    if [[ -n "${BRIDGE_PID}" ]] && kill -0 "${BRIDGE_PID}" 2>/dev/null; then
        curl -s -X POST "http://127.0.0.1:${BRIDGE_PORT}/api/shutdown" >/dev/null 2>&1 || true
        sleep 0.2
        kill "${BRIDGE_PID}" 2>/dev/null || true
    fi
}
trap cleanup EXIT INT TERM

if [[ "${NO_BRIDGE}" != "1" && -x "${PURE}/jotbridge" ]]; then
    echo "[jot-os] Starting Subscription AI CLI bridge on http://127.0.0.1:${BRIDGE_PORT} (0 API key)"
    "${PURE}/jotbridge" --serve --port "${BRIDGE_PORT}" &
    BRIDGE_PID=$!
    sleep 0.4
fi

echo "[jot-os] Open http://127.0.0.1:${PORT}/#desk (jot OS Desktop) | http://127.0.0.1:${PORT}/ (Creative Brain) | http://127.0.0.1:${PORT}/#opt (Self-Optimizer)"
if [[ -n "${BRIDGE_PID}" ]]; then
    "${PURE}/jotos" --demo --port "${PORT}" --web-dir "${WEB}" --ollama-port "${BRIDGE_PORT}"
else
    "${PURE}/jotos" --demo --port "${PORT}" --web-dir "${WEB}"
fi
