# User-level deploy (no sudo): design

Status: built (branch `feat/userlevel-deploy`). How to run: `docs/live.md`, "Any Linux machine, no sudo".

## Why

The Oracle kit (`deploy/oracle/`) needs a VM of our own: sudo, systemd units and, optionally, Docker for Redpanda. Oracle's signup needs a credit card, so the first always-on host is a shared university server. There the account has no passwordless sudo, can't use Docker, and has no systemd lingering. A recorder already runs on that server the same way this kit does: tmux, a restart loop, and a crontab `@reboot` line.

## Decisions

- **One folder holds everything** (`$SENTINALOPS_HOME`, e.g. `/project`): `repo/`, `venv/`, `state/{models,data,live,mlflow}`, `logs/`, `run/` and `sentinalops.env`.
  - Removing the folder removes the deploy.
  - It stays apart from any recorder checkout, so updating one never breaks the other.
- **Supervision is tmux plus a restart loop**, not systemd.
  - `run.sh` restarts its process 10 s after any exit, rotates the log past 50 MB and records the child's PID.
  - `stop.sh` writes `STOP`, sends SIGTERM, waits 30 s, then SIGKILL.
  - `start.sh` refuses to start a second copy.
- **The same processes as on Oracle, plus the API:** MLflow, the live pipeline, the heal service (one thread, `nice 10`) and the API.
  - The API and MLflow bind to 127.0.0.1 only; a laptop reaches them through an SSH tunnel.
  - Other users of a shared machine can still reach localhost ports. Nothing secret is served, and `/score` only adds ledger rows.
- **No Docker, no sudo**, so the bus is in-memory (one process) and the Feast online store is SQLite.
- **CPU-only PyTorch** is installed first, from PyTorch's index. On x86 the default wheel bundles CUDA (gigabytes), and a shared GPU is not ours to use.
- **First champion from recorded data.**
  - `--recorded DIR` builds the training table from a recorder's folder, reading only, and trains `logit_v2`, the best preliminary model by AP.
  - The 11 Dec freeze replaces it.
- **The monitor is shared.** `deploy/oracle/monitor.py` takes the log source, the process-state check and the process list as arguments. The user-level `monitor.py` passes log files and PID files, and adds the API health line.
