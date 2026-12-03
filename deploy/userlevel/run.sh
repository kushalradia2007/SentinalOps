#!/usr/bin/env bash
# Run one SentinalOps process forever: restart it 10 s after any exit, until $BASE/STOP exists.
#
#   run.sh <name> <command...>
#
# Logs go to $BASE/logs/<name>.log (rotated past 50 MB, 5 kept); the child's PID is in
# $BASE/run/<name>.pid so stop.sh can send it SIGTERM. start.sh launches one of these per tmux window.
set -uo pipefail

HERE="$(cd "$(dirname "$0")" && pwd)"
BASE="${SENTINALOPS_HOME:-$(cd "$HERE/../../.." && pwd)}"
NAME="$1"; shift
LOG="$BASE/logs/$NAME.log"
PIDFILE="$BASE/run/$NAME.pid"
mkdir -p "$BASE/logs" "$BASE/run"

if [ -f "$BASE/sentinalops.env" ]; then
  set -a; . "$BASE/sentinalops.env"; set +a
fi

note() { echo "{\"ts\": \"$(date -u +%FT%TZ)\", \"msg\": \"wrapper: $1\", \"name\": \"$NAME\"$2}" >> "$LOG"; }

while true; do
  if [ -f "$LOG" ] && [ "$(stat -c %s "$LOG")" -gt 52428800 ]; then
    for i in 4 3 2 1; do [ -f "$LOG.$i" ] && mv "$LOG.$i" "$LOG.$((i+1))"; done
    mv "$LOG" "$LOG.1"
  fi
  note "starting" ""
  "$@" >> "$LOG" 2>&1 &
  child=$!
  echo "$child" > "$PIDFILE"
  wait "$child"
  code=$?
  rm -f "$PIDFILE"
  note "exited" ", \"code\": $code"
  [ -f "$BASE/STOP" ] && break
  sleep 10
  [ -f "$BASE/STOP" ] && break
done
