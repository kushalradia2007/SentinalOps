"""``python -m sentinalops.loadtest {api,pipeline}`` (docs/perf/README.md)."""

from __future__ import annotations

import argparse
from pathlib import Path


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(prog="python -m sentinalops.loadtest")
    sub = ap.add_subparsers(dest="cmd", required=True)
    api = sub.add_parser("api", help="the HTTP API under Locust, one step per user count")
    api.add_argument("--users", default="1,10,20,50", help="comma-separated steps")
    api.add_argument("--seconds", type=int, default=30, help="per step")
    api.add_argument("--no-online", action="store_true", help="leave out the Feast endpoints")
    api.add_argument("--target-p99-ms", type=float, default=100.0)
    api.add_argument("--target-users", type=int, default=10)
    pipe = sub.add_parser("pipeline", help="processor cost, headroom and event-to-prediction delay")
    pipe.add_argument(
        "--headroom-seconds", type=int, default=1800, help="simulated traffic replayed flat out"
    )
    pipe.add_argument("--live-seconds", type=int, default=120, help="real-time run")
    pipe.add_argument("--trades-per-s", type=float, default=20.0)
    for p in (api, pipe):
        p.add_argument("--out", type=Path, default=Path("docs/perf"))
        p.add_argument("--model", type=Path, default=None, help="default: train a quick champion")
        p.add_argument("--name", default=None, help="report file name (default: <kind>-<date>-<os>-<arch>)")
    args = ap.parse_args(argv)
    if args.cmd == "api":
        from sentinalops.loadtest.api import run_api

        run_api(
            [int(u) for u in args.users.split(",")],
            args.seconds,
            args.out,
            args.model,
            online=not args.no_online,
            target_p99_ms=args.target_p99_ms,
            target_users=args.target_users,
            name=args.name,
        )
    else:
        from sentinalops.loadtest.pipeline import run_pipeline

        run_pipeline(
            args.out, args.headroom_seconds, args.live_seconds, args.trades_per_s, args.model, args.name
        )


if __name__ == "__main__":
    main()
