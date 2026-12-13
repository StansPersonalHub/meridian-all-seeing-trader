#!/usr/bin/env bash
# Meridian All-Seeing Eye — 24/7 Auto-Restarting Paper Trading Supervisor
# Usage: ./scripts/run_24_7.sh (or inside tmux / screen / systemd)

set -u
ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

mkdir -p logs

echo "[Meridian] Starting 24/7 autonomous paper-trading supervisor in $ROOT_DIR"
while true; do
  TS="$(date -u '+%Y-%m-%dT%H:%M:%SZ')"
  echo "[$TS] Launching Meridian server (http://0.0.0.0:8000)..." | tee -a logs/meridian_supervisor.log
  python3 run.py 2>&1 | tee -a logs/meridian_runtime.log
  EXIT_CODE=$?
  TS_END="$(date -u '+%Y-%m-%dT%H:%M:%SZ')"
  echo "[$TS_END] Meridian exited with code $EXIT_CODE. Restarting in 5s..." | tee -a logs/meridian_supervisor.log
  sleep 5
done
