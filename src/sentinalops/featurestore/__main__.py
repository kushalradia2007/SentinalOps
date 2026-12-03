"""``python -m sentinalops.featurestore {apply,export,materialize}`` (docs/feature-store.md).

- ``apply``: register the definitions (idempotent; the services do it on start too).
- ``export``: write Feast offline files for new or changed hours of the feature table.
- ``materialize``: load the newest exported vector per symbol into the online store.

Settings come from the environment like the services (``DATA_DIR``, ``FEAST_ONLINE``, ``REDIS_URL``).
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(prog="python -m sentinalops.featurestore", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("apply")
    ex = sub.add_parser("export")
    ex.add_argument("--table-dir", type=Path, default=Path("data/features"),
                    help="the hourly feature table (date=*/hour=*.parquet)")
    mat = sub.add_parser("materialize")
    mat.add_argument("--hours", type=float, default=1.0, help="how far back to look for the newest vector")
    args = ap.parse_args(argv)

    from sentinalops.config import Settings, get_domain_config
    from sentinalops.featurestore import offline, store
    from sentinalops.logging import configure_logging

    settings = Settings.from_env()
    configure_logging(settings.log_level)
    cfg = get_domain_config(settings.domain_config)
    if args.cmd == "export":
        out = offline.export(args.table_dir, store.offline_dir(settings), cfg.feature_names)
    else:
        fs = store.open_store(settings, cfg)
        out = {"applied": [v.name for v in fs.list_feature_views()],
               "registry": str(store.feast_dir(settings))}
        if args.cmd == "materialize":
            now = int(time.time() * 1000)
            offline.materialize(fs, now - int(args.hours * 3_600_000), now)
            out["materialized_hours"] = args.hours
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
