#!/usr/bin/env bash
# Start SentinalOps in tmux session "sentinalops_live": one window per process (no-op if running).
#
#   windows: mlflow, live (pipeline), heal, api, and prometheus + grafana when MONITORING=1
#   attach: tmux attach -t sentinalops_live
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
HEAL="env OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 nice -n 10 $(q "$PY") -m sentinalops.live --role heal --heal-interval-min 5 --metrics-port ${HEAL_METRICS_PORT:-9111}"
LIVE="$(q "$PY") -m sentinalops.live --role pipeline --bus memory --data-dir $(q "$STATE/live") --metrics-port ${PIPELINE_METRICS_PORT:-9110} ${SENTINALOPS_LIVE_FLAGS:-}"
API="$(q "$PY") -m uvicorn --factory sentinalops.serving.app:create_app --host 127.0.0.1 --port ${API_PORT:-8000} --workers 1"
MLF="$(q "$BASE/venv/bin/mlflow") server --host 127.0.0.1 --port ${MLFLOW_PORT:-5000} --workers 1 --backend-store-uri $(q "sqlite:///$STATE/mlflow/mlflow.db") --artifacts-destination $(q "$STATE/mlflow/artifacts")"

cd "$BASE/repo"
tmux new-session -d -s "$SESSION" -n mlflow "$(q "$RUN") mlflow $MLF"
for _ in $(seq 1 30); do (exec 3<>"/dev/tcp/127.0.0.1/${MLFLOW_PORT:-5000}") 2>/dev/null && break; sleep 2; done
tmux new-window -t "$SESSION" -n live "$(q "$RUN") live $LIVE"
tmux new-window -t "$SESSION" -n heal "$(q "$RUN") heal $HEAL"
tmux new-window -t "$SESSION" -n api "$(q "$RUN") api $API"
if [ "${MONITORING:-0}" = 1 ]; then
  OPT="$BASE/opt"
  PROM="$(q "$OPT/prometheus/prometheus") --config.file=$(q "$STATE/prometheus/prometheus.yml") --storage.tsdb.path=$(q "$STATE/prometheus/data") --storage.tsdb.retention.time=30d --web.listen-address=127.0.0.1:${PROMETHEUS_PORT:-9090}"
  # Grafana reads its paths and settings from GF_* variables; provisioning comes from the repo.
  GRAF="env GF_PATHS_DATA=$(q "$STATE/grafana/data") GF_PATHS_LOGS=$(q "$STATE/grafana/logs") GF_PATHS_PLUGINS=$(q "$STATE/grafana/plugins") GF_PATHS_PROVISIONING=$(q "$BASE/repo/infra/grafana/provisioning") GF_SERVER_HTTP_ADDR=127.0.0.1 GF_SERVER_HTTP_PORT=${GRAFANA_PORT:-3000} GF_ANALYTICS_REPORTING_ENABLED=false GF_ANALYTICS_CHECK_FOR_UPDATES=false GF_AUTH_ANONYMOUS_ENABLED=true GF_AUTH_ANONYMOUS_ORG_ROLE=Viewer GF_DASHBOARDS_DEFAULT_HOME_DASHBOARD_PATH=$(q "$BASE/repo/infra/grafana/dashboards/sentinalops.json") PROMETHEUS_URL=http://127.0.0.1:${PROMETHEUS_PORT:-9090} SENTINALOPS_DASHBOARDS=$(q "$BASE/repo/infra/grafana/dashboards") $(q "$OPT/grafana/bin/grafana") server --homepath $(q "$OPT/grafana")"
  tmux new-window -t "$SESSION" -n prometheus "$(q "$RUN") prometheus $PROM"
  tmux new-window -t "$SESSION" -n grafana "$(q "$RUN") grafana $GRAF"
fi
echo "started (tmux attach -t $SESSION; logs in $BASE/logs)"
