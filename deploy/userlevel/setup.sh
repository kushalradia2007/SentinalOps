#!/usr/bin/env bash
# Install or update SentinalOps under one folder, as an ordinary user: no sudo, no Docker, no systemd.
# For shared machines (a university server). Idempotent.
#
#   SENTINALOPS_HOME=/project bash setup.sh                         # champion trained on simulated data
#   SENTINALOPS_HOME=/project bash setup.sh --recorded DIR          # champion trained on recorded Binance data
#   SENTINALOPS_HOME=/project bash setup.sh --recorded DIR --cron   # also start at boot (@reboot crontab line)
#   ... --monitoring                                                 # also Prometheus + Grafana (downloads)
#
# Layout under $SENTINALOPS_HOME: repo/ venv/ opt/ state/{models,data,live,mlflow,prometheus,grafana} logs/ run/
# and sentinalops.env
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
PIPELINE_METRICS_PORT="${PIPELINE_METRICS_PORT:-9110}"
HEAL_METRICS_PORT="${HEAL_METRICS_PORT:-9111}"
PROMETHEUS_PORT="${PROMETHEUS_PORT:-9090}"
GRAFANA_PORT="${GRAFANA_PORT:-3000}"
PROMETHEUS_VERSION="${PROMETHEUS_VERSION:-3.16.0}"
GRAFANA_VERSION="${GRAFANA_VERSION:-13.3.2}"
RECORDED=""
CRON=0
MONITORING=0
while [ $# -gt 0 ]; do
  case "$1" in
    --recorded) RECORDED="$2"; shift 2 ;;
    --cron) CRON=1; shift ;;
    --monitoring) MONITORING=1; shift ;;
    *) echo "unknown option: $1" >&2; exit 2 ;;
  esac
done
REPO="$BASE/repo"
VENV="$BASE/venv"
STATE="$BASE/state"
OPT="$BASE/opt"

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
# Keep the Grafana admin password across re-runs; make a random one the first time.
GRAFANA_PASSWORD="$(grep -s '^GF_SECURITY_ADMIN_PASSWORD=' "$BASE/sentinalops.env" | cut -d= -f2- || true)"
[ -n "$GRAFANA_PASSWORD" ] || GRAFANA_PASSWORD="$("$VENV/bin/python" -c 'import secrets; print(secrets.token_urlsafe(18))')"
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
PIPELINE_METRICS_PORT=$PIPELINE_METRICS_PORT
HEAL_METRICS_PORT=$HEAL_METRICS_PORT
PROMETHEUS_PORT=$PROMETHEUS_PORT
GRAFANA_PORT=$GRAFANA_PORT
MONITORING=$MONITORING
SENTINALOPS_LIVE_FLAGS=
GF_SECURITY_ADMIN_PASSWORD=$GRAFANA_PASSWORD
EOF
chmod 600 "$BASE/sentinalops.env"  # holds the Grafana password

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
# The anomaly side score and the persistence baseline for the metrics (docs/metrics.md).
TRAIN_DATA="synthetic"
[ -n "$RECORDED" ] && [ -d "$STATE/data/processed/features" ] && TRAIN_DATA="$STATE/data/processed/features"
for pair in "zscore_v1:anomaly" "persistence_v1:baseline"; do
  out="$STATE/models/${pair#*:}.joblib"
  if [ -f "$out" ]; then echo "keeping existing $out"; continue; fi
  (cd "$REPO" && MLFLOW_TRACKING_URI="" "$VENV/bin/python" -m sentinalops.training.train --model "${pair%%:*}" \
    --data "$TRAIN_DATA" --out "$out")
done

if [ "$MONITORING" = 1 ]; then
  echo "== 6b monitoring: Prometheus $PROMETHEUS_VERSION and Grafana $GRAFANA_VERSION in $OPT"
  mkdir -p "$OPT" "$STATE"/prometheus/data "$STATE"/grafana/data "$STATE"/grafana/logs "$STATE"/grafana/plugins
  fetch() {  # <url> <checksum url>: download once, verify SHA-256, unpack into $OPT
    local url="$1" sums="$2" name want
    name="$(basename "$url")"
    if [ ! -f "$OPT/$name" ]; then
      curl -fsSL --retry 3 -o "$OPT/$name.part" "$url"
      mv "$OPT/$name.part" "$OPT/$name"
    fi
    want="$(curl -fsSL --retry 3 "$sums" | grep -F "$name" | awk '{print $1}' | head -1)"
    [ -n "$want" ] || want="$(curl -fsSL --retry 3 "$sums" | awk '{print $1}' | head -1)"  # a bare .sha256 file
    if ! echo "$want  $OPT/$name" | sha256sum -c -; then
      mv "$OPT/$name" "$OPT/$name.bad"
      echo "checksum mismatch for $name (kept as $name.bad)" >&2
      exit 1
    fi
    tar -xzf "$OPT/$name" -C "$OPT"
  }
  PDIR="prometheus-$PROMETHEUS_VERSION.linux-amd64"
  if [ ! -x "$OPT/prometheus/prometheus" ]; then
    fetch "https://github.com/prometheus/prometheus/releases/download/v$PROMETHEUS_VERSION/$PDIR.tar.gz" \
          "https://github.com/prometheus/prometheus/releases/download/v$PROMETHEUS_VERSION/sha256sums.txt"
    ln -sfn "$OPT/$PDIR" "$OPT/prometheus"
  fi
  if [ ! -x "$OPT/grafana/bin/grafana" ]; then
    GTAR="grafana-$GRAFANA_VERSION.linux-amd64.tar.gz"
    fetch "https://dl.grafana.com/oss/release/$GTAR" "https://dl.grafana.com/oss/release/$GTAR.sha256"
    ln -sfn "$(find "$OPT" -maxdepth 1 -type d -name "grafana*$GRAFANA_VERSION*" | head -1)" "$OPT/grafana"
  fi
  # Scrape targets on this machine only. The recorder is not scraped: it runs without --metrics-port.
  cat > "$STATE/prometheus/prometheus.yml" <<EOF
global:
  scrape_interval: 5s
  evaluation_interval: 15s
rule_files:
  - $REPO/infra/prometheus/alerts.yml
scrape_configs:
  - job_name: sentinalops-api
    metrics_path: /metrics/
    static_configs: [{targets: ["127.0.0.1:$API_PORT"]}]
  - job_name: sentinalops-pipeline
    static_configs: [{targets: ["127.0.0.1:$PIPELINE_METRICS_PORT"]}]
  - job_name: sentinalops-heal
    static_configs: [{targets: ["127.0.0.1:$HEAL_METRICS_PORT"]}]
EOF
  "$OPT/prometheus/promtool" check config "$STATE/prometheus/prometheus.yml"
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
[ "$MONITORING" = 1 ] && echo "Grafana: user admin, password in $BASE/sentinalops.env (GF_SECURITY_ADMIN_PASSWORD)"
echo "Start:   $REPO/deploy/userlevel/start.sh"
echo "Status:  $REPO/deploy/userlevel/status.sh      (status.sh live: refresh every 10 s)"
echo "Stop:    $REPO/deploy/userlevel/stop.sh"
