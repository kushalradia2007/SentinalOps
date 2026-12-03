# Helpers for setup.sh (sourced; tested in tests/test_userlevel_deploy.py).

# pick_sum <file name> < checksum text: the SHA-256 for that file. Reads both formats:
# a sums list ("<hash>  <name>" per line, as Prometheus publishes) and a bare ".sha256" file
# holding only the hash (as Grafana publishes). Prints nothing if neither matches. Never fails,
# so it is safe under `set -euo pipefail` (grep would exit 1 on "no match").
pick_sum() {
  awk -v name="$1" '
    { f = $2; sub(/^\*/, "", f) }
    NF >= 2 && f == name { print $1; found = 1; exit }
    NR == 1 && NF == 1 { bare = $1 }
    END { if (!found && bare != "") print bare }
  '
}
