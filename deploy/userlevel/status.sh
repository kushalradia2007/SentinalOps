#!/usr/bin/env bash
# status.sh        one snapshot (processes, live pipeline, heal, ledger, API health, disk)
# status.sh live   refresh every 10 s (Ctrl-C to quit)
HERE="$(cd "$(dirname "$0")" && pwd)"
BASE="${SENTINALOPS_HOME:-$(cd "$HERE/../../.." && pwd)}"
export SENTINALOPS_HOME="$BASE"
PY="$BASE/venv/bin/python"
if [ "${1:-}" = "live" ]; then
  exec watch -n 10 -t "$PY $HERE/monitor.py"
fi
exec "$PY" "$HERE/monitor.py"
