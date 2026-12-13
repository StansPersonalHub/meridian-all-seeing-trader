#!/usr/bin/env bash
# ==============================================================================
# Meridian All-Seeing Eye — 24/7 Crash-Resilient Supervisor (macOS M5 Pro & Linux)
#
# Guarantees zero data loss across crashes, transient network drops, or restarts:
#   1. Prevents macOS sleep via `caffeinate -is` while running.
#   2. Creates a consistent SQLite online backup of `meridian.db` before every launch
#      (keeps the latest 24 snapshots in `backups/`).
#   3. Automatically restarts `python3 run.py` if it exits unexpectedly, with
#      bounded backoff (3s -> 15s) and timestamped logs in `logs/meridian_supervisor.log`.
#   4. Cleanly stops on Ctrl+C (SIGINT) or SIGTERM.
# ==============================================================================

set -u

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "${PROJECT_DIR}"

mkdir -p logs backups

LOG_FILE="${PROJECT_DIR}/logs/meridian_supervisor.log"
PYTHON_BIN="${PYTHON_BIN:-python3}"
BACKOFF_SEC=3
MAX_BACKOFF_SEC=15
CHILD_PID=""

log() {
  local ts
  ts="$(date -u +"%Y-%m-%d %H:%M:%S UTC")"
  echo "[${ts}] $*" | tee -a "${LOG_FILE}"
}

backup_state() {
  if [[ -f "${PROJECT_DIR}/meridian.db" ]]; then
    local stamp dest
    stamp="$(date -u +"%Y%m%d_%H%M%S")"
    dest="${PROJECT_DIR}/backups/meridian_${stamp}.db"
    "${PYTHON_BIN}" -c "
import sqlite3, sys
src = sqlite3.connect(sys.argv[1], timeout=15.0)
dst = sqlite3.connect(sys.argv[2])
try:
    src.backup(dst)
finally:
    dst.close()
    src.close()
" "${PROJECT_DIR}/meridian.db" "${dest}" 2>>"${LOG_FILE}" && \
      log "Snapshot backup saved -> backups/meridian_${stamp}.db"

    # Keep only the 24 most recent backups
    ls -1t "${PROJECT_DIR}"/backups/meridian_*.db 2>/dev/null | tail -n +25 | xargs -r rm -f
  fi
}

cleanup() {
  log "Received stop signal — shutting down Meridian cleanly..."
  if [[ -n "${CHILD_PID}" ]] && kill -0 "${CHILD_PID}" 2>/dev/null; then
    kill -TERM "${CHILD_PID}" 2>/dev/null || true
    wait "${CHILD_PID}" 2>/dev/null || true
  fi
  backup_state
  log "Meridian supervisor exited cleanly."
  exit 0
}

trap cleanup INT TERM

log "============================================================"
log "Starting Meridian 24/7 Watchdog Supervisor (PAPER TRADING ONLY)"
log "Project: ${PROJECT_DIR}"
log "Python : $(command -v "${PYTHON_BIN}")"
log "============================================================"

while true; do
  backup_state
  START_EPOCH="$(date +%s)"
  log "Launching Meridian Trading Desk (python3 run.py)..."

  if [[ "$(uname -s)" == "Darwin" ]] && command -v caffeinate >/dev/null 2>&1; then
    caffeinate -is "${PYTHON_BIN}" run.py >> "${LOG_FILE}" 2>&1 &
  else
    "${PYTHON_BIN}" run.py >> "${LOG_FILE}" 2>&1 &
  fi
  CHILD_PID=$!

  wait "${CHILD_PID}"
  EXIT_CODE=$?
  CHILD_PID=""
  RUN_SECONDS=$(( $(date +%s) - START_EPOCH ))

  if [[ ${EXIT_CODE} -eq 0 ]]; then
    log "Meridian exited cleanly (code 0). Stopping supervisor."
    backup_state
    exit 0
  fi

  # Reset backoff if the process stayed healthy for at least 2 minutes
  if [[ ${RUN_SECONDS} -ge 120 ]]; then
    BACKOFF_SEC=3
  fi

  log "WARNING: Meridian exited unexpectedly with code ${EXIT_CODE} after ${RUN_SECONDS}s."
  log "All SQLite state & SHA-256 audit chain are preserved on disk. Restarting in ${BACKOFF_SEC}s..."
  sleep "${BACKOFF_SEC}"

  BACKOFF_SEC=$(( BACKOFF_SEC * 2 ))
  if [[ ${BACKOFF_SEC} -gt ${MAX_BACKOFF_SEC} ]]; then
    BACKOFF_SEC=${MAX_BACKOFF_SEC}
  fi
done
