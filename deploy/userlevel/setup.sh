#!/usr/bin/env bash
# Install or update SentinalOps under one folder, as an ordinary user: no sudo, no Docker, no systemd.
# For shared machines (a university server). Idempotent.
#
#   SENTINALOPS_HOME=/project bash setup.sh                         # champion trained on simulated data
#   SENTINALOPS_HOME=/project bash setup.sh --recorded DIR          # champion trained on recorded Binance data
#   SENTINALOPS_HOME=/project bash setup.sh --recorded DIR --cron   # also start at boot (@reboot crontab line)
#
# Layout under $SENTINALOPS_HOME: repo/ venv/ state/{models,data,live,mlflow} logs/ run/ sentinalops.env
# Then: $SENTINALOPS_HOME/repo/deploy/userlevel/start.sh (and stop.sh, status.sh).
# The in-memory bus runs in one process; Feast's online store is SQLite (Redis would need sudo).
set -euo pipefail

BASE="${SENTINALOPS_HOME:-/project}"
REPO_URL="${REPO_URL:-https://github.com/kushalradia2007/SentinalOps.git}"
BRANCH="${BRANCH:-main}"
PYTHON="${PYTHON:-python3}"
CHAMPION_MODEL="${CHAMPION_MODEL:-logit_v2}"
API_PORT="${API_PORT:-8000}"
MLFLOW_PORT="${MLFLOW_PORT:-5000}"
RECORDED=""
CRON=0
while [ $# -gt 0 ]; do
  case "$1" in
    --recorded) RECORDED="$2"; shift 2 ;;
    --cron) CRON=1; shift ;;
    *) echo "unknown option: $1" >&2; exit 2 ;;
  esac
done
REPO="$BASE/repo"
VENV="$BASE/venv"
STATE="$BASE/state"

echo "== 1/7 checks"
[ -d "$BASE" ] && [ -w "$BASE" ] || { echo "$BASE must exist and be writable by $(id -un)" >&2; exit 1; }
"$PYTHON" -c 'import sys; sys.exit(sys.version_info < (3, 11))' || { echo "need Python 3.11 or newer ($PYTHON)" >&2; exit 1; }
for c in git tmux curl; do command -v "$c" >/dev/null || { echo "missing: $c" >&2; exit 1; }; done
[ -z "$RECORDED" ] || [ -d "$RECORDED" ] || { echo "no recorded data at $RECORDED" >&2; exit 1; }
mkdir -p "$STATE"/{models,data,live,mlflow/artifacts} "$BASE"/{logs,run}

echo "== 2/7 code in $REPO (branch $BRANCH)"
if [ -d "$REPO/.git" ]; then
  git -C "$REPO" fetch -q origin "$BRANCH" && git -C "$REPO" checkout -q "$BRANCH" && git -C "$REPO" pull -q --ff-only origin "$BRANCH"
else
  git clone -q --branch "$BRANCH" "$REPO_URL" "$REPO"
fi
git -C "$REPO" log --oneline -1

echo "== 3/7 python environment"
[ -x "$VENV/bin/python" ] || "$PYTHON" -m venv "$VENV"
"$VENV/bin/pip" install -q --upgrade pip
# CPU-only torch first, from PyTorch's own index: the default wheel on x86 bundles CUDA (gigabytes).
"$VENV/bin/pip" install -q torch --index-url https://download.pytorch.org/whl/cpu
"$VENV/bin/pip" install -q -e "$REPO[anomaly,explain,drift,featurestore]" "mlflow>=3.10,<4"

echo "== 4/7 pre-flight: can this machine receive Binance data?"
"$VENV/bin/python" "$REPO/deploy/oracle/preflight.py" --seconds 10

echo "== 5/7 configuration"
cat > "$BASE/sentinalops.env" <<EOF
MODEL_PATH=$STATE/models/champion.joblib
DATA_DIR=$STATE/data
DOMAIN_CONFIG=$REPO/configs/domain_liquidity.yaml
LOG_LEVEL=INFO
MLFLOW_TRACKING_URI=http://127.0.0.1:$MLFLOW_PORT
MLFLOW_DISABLE_AGENT_HINT=1
ITERATIVE_DO_NOT_TRACK=1
DO_NOT_TRACK=1
FEAST_ONLINE=sqlite
FEAST_USAGE=False
API_PORT=$API_PORT
MLFLOW_PORT=$MLFLOW_PORT
SENTINALOPS_LIVE_FLAGS=
EOF

echo "== 6/7 champion model"
MODEL_PATH="$STATE/models/champion.joblib"
if [ -f "$MODEL_PATH" ]; then
  echo "keeping existing $MODEL_PATH"
else
  set -a; . "$BASE/sentinalops.env"; set +a
  export MLFLOW_TRACKING_URI=""  # MLflow isn't running yet
  cd "$REPO"
  if [ -n "$RECORDED" ]; then
    # Read-only on the recorder's folder: the table is written under $STATE.
    "$VENV/bin/python" -m sentinalops.data.pipeline --data-dir "$RECORDED" --out "$STATE/data/processed/features" \
      --config "$REPO/configs/domain_liquidity.yaml"
    "$VENV/bin/python" -m sentinalops.training.train --model "$CHAMPION_MODEL" \
      --data "$STATE/data/processed/features" --out "$MODEL_PATH"
  else
    "$VENV/bin/python" -m sentinalops.training.train --out "$MODEL_PATH"
  fi
fi

echo "== 7/7 start at boot"
LINE="@reboot $REPO/deploy/userlevel/start.sh >> $BASE/logs/cron.log 2>&1"
if [ "$CRON" = 1 ]; then
  if crontab -l 2>/dev/null | grep -qF "$REPO/deploy/userlevel/start.sh"; then
    echo "crontab already has the @reboot line"
  else
    (crontab -l 2>/dev/null; echo "$LINE") | crontab -
    echo "added to crontab: $LINE"
  fi
else
  echo "skipped (pass --cron to add: $LINE)"
fi
chmod +x "$REPO"/deploy/userlevel/*.sh

echo
echo "Start:   $REPO/deploy/userlevel/start.sh"
echo "Status:  $REPO/deploy/userlevel/status.sh      (status.sh live: refresh every 10 s)"
echo "Stop:    $REPO/deploy/userlevel/stop.sh"
