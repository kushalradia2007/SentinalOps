#!/usr/bin/env bash
# Start SentinalOps in tmux session "sentinalops_live": one window per process (no-op if running).
#
#   windows: mlflow, live (pipeline), heal, api      attach: tmux attach -t sentinalops_live
set -euo pipefail

HERE="$(cd "$(dirname "$0")" && pwd)"
BASE="${SENTINALOPS_HOME:-$(cd "$HERE/../../.." && pwd)}"
SESSION="${SENTINALOPS_SESSION:-sentinalops_live}"
ENV_FILE="$BASE/sentinalops.env"
[ -f "$ENV_FILE" ] || { echo "no $ENV_FILE: run setup.sh first" >&2; exit 1; }
set -a; . "$ENV_FILE"; set +a

if tmux has-session -t "$SESSION" 2>/dev/null; then echo "already running"; exit 0; fi
rm -f "$BASE/STOP"

PY="$BASE/venv/bin/python"
RUN="$HERE/run.sh"
STATE="$BASE/state"
q() { printf '%q ' "$@"; }

# Heal: one thread and low priority, so a retrain never starves the live pipeline.
HEAL="env OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 nice -n 10 $(q "$PY") -m sentinalops.live --role heal --heal-interval-min 5"
LIVE="$(q "$PY") -m sentinalops.live --role pipeline --bus memory --data-dir $(q "$STATE/live") ${SENTINALOPS_LIVE_FLAGS:-}"
API="$(q "$PY") -m uvicorn --factory sentinalops.serving.app:create_app --host 127.0.0.1 --port ${API_PORT:-8000} --workers 1"
MLF="$(q "$BASE/venv/bin/mlflow") server --host 127.0.0.1 --port ${MLFLOW_PORT:-5000} --workers 1 --backend-store-uri $(q "sqlite:///$STATE/mlflow/mlflow.db") --artifacts-destination $(q "$STATE/mlflow/artifacts")"

cd "$BASE/repo"
tmux new-session -d -s "$SESSION" -n mlflow "$(q "$RUN") mlflow $MLF"
for _ in $(seq 1 30); do (exec 3<>"/dev/tcp/127.0.0.1/${MLFLOW_PORT:-5000}") 2>/dev/null && break; sleep 2; done
tmux new-window -t "$SESSION" -n live "$(q "$RUN") live $LIVE"
tmux new-window -t "$SESSION" -n heal "$(q "$RUN") heal $HEAL"
tmux new-window -t "$SESSION" -n api "$(q "$RUN") api $API"
echo "started (tmux attach -t $SESSION; logs in $BASE/logs)"
