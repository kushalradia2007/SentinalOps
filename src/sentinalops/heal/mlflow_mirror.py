"""Mirror the file model registry into the MLflow Model Registry (design option A).

The file registry (``heal/registry.py``) stays in charge: serving loads ``champion.joblib`` and an
MLflow outage never stops predictions or healing. This mirror follows its events:

| File registry event | MLflow registry |
|---|---|
| ``register`` vNNN | new version of ``sentinalops-stress-btcusdt``, tagged ``sentinal_version=vNNN`` |
| ``promote`` | alias ``champion``; alias ``shadow`` on the previous champion while it shadows |
| ``shadow_end`` | ``shadow`` alias removed |
| ``rollback`` | ``champion`` back on the restored version, ``shadow`` removed |
| ``rejected`` | alias ``challenger`` on the rejected version, tag ``gates=failed`` |

Versions are matched by the ``sentinal_version`` tag, not by number (a backfill can number them
differently). ``sync`` registers whatever is missing, in order, and sets the aliases from the file
registry's state::

    python -m sentinalops.heal.mlflow_mirror sync --registry models
"""

from __future__ import annotations

import argparse
from pathlib import Path

from sentinalops.heal.registry import ModelRegistry
from sentinalops.logging import get_logger
from sentinalops.tracking import Tracker, get_tracker

log = get_logger("sentinalops.heal.mlflow")
NAME = "sentinalops-stress-btcusdt"


class RegistryMirror:
    def __init__(self, tracker: Tracker, name: str = NAME) -> None:
        self.tracker, self.name = tracker, name

    @property
    def _client(self):
        mlflow = self.tracker._mlflow
        mlflow.set_tracking_uri(self.tracker.uri)
        return mlflow.MlflowClient(self.tracker.uri)

    def _find(self, version: str):
        found = self._client.search_model_versions(
            f"name='{self.name}' and tags.sentinal_version='{version}'")
        return found[0] if found else None

    def _ensure(self, version: str, model, meta: dict) -> bool:
        """Register ``version`` in MLflow if it isn't there. True if it was added."""
        if self._find(version) is not None:
            return False
        mlflow = self.tracker._mlflow
        nested = mlflow.active_run() is not None  # e.g. inside a heal-attempt run
        tags = {"sentinal_version": version}
        with self.tracker.run(f"register-{version}", tags=tags, nested=nested) as run_id:
            uri = self.tracker.log_model(model, tags={"sentinal_version": version})
        if uri is None:
            raise RuntimeError(f"could not log model {version} to MLflow")
        tags = {"sentinal_version": version, "model_name": str(meta.get("model_name")),
                "source": str(meta.get("source")), "holdout_ap": str(meta.get("holdout_ap"))}
        mlflow.register_model(uri, self.name, tags=tags)
        log.info("mlflow model version registered", extra={"version": version, "run_id": run_id})
        return True

    def _alias(self, alias: str, version: str | None) -> None:
        client = self._client
        if version is None:
            try:
                client.delete_registered_model_alias(self.name, alias)
            except Exception:  # noqa: BLE001 - alias not set
                pass
            return
        mv = self._find(version)
        if mv is not None:
            client.set_registered_model_alias(self.name, alias, mv.version)

    def __call__(self, kind: str, details: dict) -> None:
        if not self.tracker.enabled:
            return
        if kind == "register":
            self._ensure(details["version"], details["model"], details.get("meta") or {})
        elif kind == "promote":
            self._alias("champion", details["version"])
            self._alias("shadow", details.get("shadow"))
        elif kind in ("shadow_end", "rollback"):
            if kind == "rollback":
                self._alias("champion", details["version"])
            self._alias("shadow", None)
        elif kind == "rejected":
            self._alias("challenger", details["version"])
            mv = self._find(details["version"])
            if mv is not None:
                self._client.set_model_version_tag(self.name, mv.version, "gates", "failed")

    def sync(self, registry: ModelRegistry) -> list[str]:
        """Backfill missing versions in order and align aliases. Returns the changes made."""
        if not self.tracker.enabled:
            return []
        changes: list[str] = []
        state = registry.state()
        for version in sorted(state.versions):
            if self._ensure(version, registry.load(version), state.versions[version]):
                changes.append(f"registered {version}")
        rejected = [e["version"] for e in state.events if e.get("kind") == "rejected"]
        wanted = {"champion": state.champion, "shadow": state.shadow,
                  "challenger": rejected[-1] if rejected else None}
        for alias, version in wanted.items():
            current = self._current(alias)
            if current != version:
                self._alias(alias, version)
                changes.append(f"alias {alias}: {current} -> {version}")
        return changes

    def _current(self, alias: str) -> str | None:
        try:
            return self._client.get_model_version_by_alias(self.name, alias).tags.get("sentinal_version")
        except Exception:  # noqa: BLE001 - alias not set
            return None


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="Mirror the file model registry into MLflow")
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("sync", help="register missing versions and align aliases")
    s.add_argument("--registry", default="models", help="file registry folder (holds registry.json)")
    args = ap.parse_args(argv)
    tracker = get_tracker("sentinalops-registry")
    if not tracker.enabled:
        raise SystemExit("MLFLOW_TRACKING_URI is not set (or mlflow is not installed)")
    changes = RegistryMirror(tracker).sync(ModelRegistry(Path(args.registry)))
    print("\n".join(changes) if changes else "already in sync")


if __name__ == "__main__":
    main()
