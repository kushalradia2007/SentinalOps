#!/usr/bin/env bash
# Stop SentinalOps cleanly: SIGTERM each process (30 s grace, then SIGKILL), then close the tmux session.
set -uo pipefail

HERE="$(cd "$(dirname "$0")" && pwd)"
BASE="${SENTINALOPS_HOME:-$(cd "$HERE/../../.." && pwd)}"
SESSION="${SENTINALOPS_SESSION:-sentinalops_live}"

touch "$BASE/STOP"  # the run.sh loops exit instead of restarting
pids=()
for f in "$BASE"/run/*.pid; do
  [ -f "$f" ] || continue
  pid="$(cat "$f")"
  kill -TERM "$pid" 2>/dev/null && pids+=("$pid")
done
for _ in $(seq 1 30); do
  alive=0
  for pid in "${pids[@]}"; do kill -0 "$pid" 2>/dev/null && alive=1; done
  [ "$alive" = 0 ] && break
  sleep 1
done
for pid in "${pids[@]}"; do kill -KILL "$pid" 2>/dev/null && echo "killed $pid after 30 s"; done
tmux kill-session -t "$SESSION" 2>/dev/null || true
rm -f "$BASE"/run/*.pid
echo "stopped"
