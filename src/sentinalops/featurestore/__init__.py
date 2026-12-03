"""Feast feature store: Redis online store for serving, Parquet offline store for training.

See docs/feature-store.md.
"""

import importlib.util
import logging
import os

# no usage telemetry (a no-op on Feast 0.68, kept for older versions)
os.environ.setdefault("FEAST_USAGE", "False")
logging.getLogger("feast").setLevel(logging.WARNING)  # its INFO lines are registry chatter

_PROMETHEUS_MP_VARS = ("PROMETHEUS_MULTIPROC_DIR", "PROMETHEUS_MULTIPROCESS_DIR")


def _keep_prometheus_in_process() -> None:
    """Undo Feast's process-wide switch of prometheus_client into multiprocess mode.

    Importing ``feast.metrics`` (which Feast does lazily on the first online read or write) sets
    ``PROMETHEUS_MULTIPROC_DIR`` for gunicorn workers. Every prometheus metric created afterwards
    then lives in shared files, so our per-app counters would leak across registries. We import it
    once, here, and drop the variables when they point at the temporary directory Feast created for
    itself (a directory someone configured on purpose is left alone). The setup never runs again.
    """
    if importlib.util.find_spec("feast") is None:
        return
    try:
        import feast.metrics as feast_metrics
    except Exception:  # noqa: BLE001 - Feast without its metrics module is fine
        return
    owns = getattr(feast_metrics, "_owns_mp_dir", False)
    own = getattr(feast_metrics, "_prometheus_mp_dir", None) if owns else None
    cleared = False
    for key in _PROMETHEUS_MP_VARS:
        if own and os.environ.get(key) == own:
            os.environ.pop(key, None)
            cleared = True
    if cleared:  # prometheus_client may have been imported after Feast set them: pick its storage again
        from prometheus_client import values

        values.ValueClass = values.get_value_class()


_keep_prometheus_in_process()
