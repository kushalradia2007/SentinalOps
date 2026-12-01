"""Open the feature store from settings, and read/write the online store.

``FEAST_ONLINE`` picks the online store: ``redis`` (``REDIS_URL``), ``sqlite`` (a file under
``$DATA_DIR/feast``, for laptops and tests) or empty (off). The registry is
``$DATA_DIR/feast/registry.db``. ``open_store`` applies the definitions every time (idempotent),
so the live writer and the API can start in either order on a fresh machine.
"""

from __future__ import annotations

import importlib.util
from pathlib import Path
from urllib.parse import urlparse

import pandas as pd

from sentinalops.featurestore.definitions import (
    ENTITY,
    FEATURE_VIEW,
    PROJECT,
    TICK_TS,
    definitions,
    to_feast_frame,
)
from sentinalops.stream.processor import ALLOWED_LATENESS_MS


class FeatureStoreUnavailable(RuntimeError):
    """Feast is off, not installed, or its online store cannot be reached."""


def available() -> bool:
    return importlib.util.find_spec("feast") is not None


def feast_dir(settings) -> Path:
    return Path(settings.data_dir) / "feast"


def offline_dir(settings) -> Path:
    return feast_dir(settings) / "offline"


def max_age_ms(cfg) -> int:
    """Oldest online vector still scored: the pipeline's staleness limit plus its emit delay."""
    return cfg.stale_ms + ALLOWED_LATENESS_MS


def redis_connection(url: str) -> str:
    """``redis://[:password@]host:port[/db]`` -> Feast's ``host:port[,db=N][,password=...]``."""
    u = urlparse(url if "://" in url else f"redis://{url}")
    out = f"{u.hostname or 'localhost'}:{u.port or 6379}"
    db = (u.path or "").strip("/")
    if db:
        out += f",db={int(db)}"
    if u.password:
        out += f",password={u.password}"
    return out


def repo_config(settings):
    from feast.repo_config import RepoConfig

    kind = settings.feast_online
    root = feast_dir(settings)
    if kind == "redis":
        online = {"type": "redis", "connection_string": redis_connection(settings.redis_url)}
    else:
        online = {"type": "sqlite", "path": str(root / "online.db")}
    return RepoConfig(project=PROJECT, registry=str(root / "registry.db"), provider="local",
                      online_store=online, offline_store={"type": "file"},
                      entity_key_serialization_version=3, repo_path=str(root))


def open_store(settings, cfg):
    """A ready ``FeatureStore`` with our definitions applied. Raises ``FeatureStoreUnavailable``."""
    if not settings.feast_online:
        raise FeatureStoreUnavailable("feature store is off (set FEAST_ONLINE=redis or sqlite)")
    if not available():
        raise FeatureStoreUnavailable("feast is not installed (pip install -e .[featurestore])")
    from feast import FeatureStore

    root = feast_dir(settings)
    offline_dir(settings).mkdir(parents=True, exist_ok=True)
    store = FeatureStore(config=repo_config(settings), repo_path=str(root))
    store.apply(list(definitions(cfg, offline_dir(settings))))
    return store


class OnlineFeatures:
    """The latest feature vector per symbol in the online store."""

    def __init__(self, store, cfg) -> None:
        self.store, self.names = store, cfg.feature_names
        self.refs = [f"{FEATURE_VIEW}:{n}" for n in [*self.names, TICK_TS]]
        self._newest: dict[str, int] = {}

    def write(self, ticks: list[dict]) -> int:
        """Write the newest tick per symbol (older or repeated ticks are dropped). Returns rows written."""
        newest: dict[str, dict] = {}
        for t in ticks:
            sym, ts = t["symbol"], int(t["ts_ms"])
            if ts > self._newest.get(sym, -1) and ts > int(newest.get(sym, {}).get("ts_ms", -1)):
                newest[sym] = t
        if not newest:
            return 0
        rows = pd.DataFrame([{"symbol": t["symbol"], "ts_ms": int(t["ts_ms"]), **t["features"]}
                             for t in newest.values()])
        self.store.write_to_online_store(FEATURE_VIEW, to_feast_frame(rows, self.names))
        for sym, t in newest.items():
            self._newest[sym] = int(t["ts_ms"])
        return len(newest)

    def read(self, symbol: str) -> tuple[dict[str, float], int] | None:
        """(features, tick_ts_ms) for ``symbol``; None when the store has nothing for it."""
        got = self.store.get_online_features(features=self.refs, entity_rows=[{ENTITY: symbol}]).to_dict()
        ts = got.get(TICK_TS, [None])[0]
        if ts is None:
            return None
        features = {n: (float("nan") if got[n][0] is None else float(got[n][0])) for n in self.names}
        return features, int(ts)
