"""Prediction ledger (chunk 34): every prediction, its outcome once matured, and the scores.

SQLite, append-only: two insert-only tables, nothing is ever updated or deleted.

- ``predictions``: one row per ``StressPrediction`` plus the feature snapshot it was scored on.
- ``outcomes``: one row per verified tick (``OutcomeLabel``), whoever produced it.

A prediction's outcome is the outcome row with the same ``symbol``, ``ts_ms`` and
``horizon_s``. Writes are idempotent (a replayed message is ignored), so the ledger can be fed
from a topic that delivers at least once.

Each matured prediction is one of: ``hit`` (alert, stress came), ``miss`` (no alert, stress
came), ``false_alarm``, ``correct_negative``, or ``void`` (outcome unknowable; excluded from
every metric). Predictions whose outcome has not arrived yet are ``pending``.
"""

from __future__ import annotations

import json
import math
import sqlite3
import threading
from collections.abc import Iterator
from contextlib import closing, contextmanager, nullcontext
from dataclasses import asdict, dataclass
from pathlib import Path

from sentinalops.schemas import OutcomeLabel, StressPrediction

_SCHEMA = """
CREATE TABLE IF NOT EXISTS predictions (
    prediction_id TEXT PRIMARY KEY,
    symbol        TEXT    NOT NULL,
    ts_ms         INTEGER NOT NULL,
    horizon_s     INTEGER NOT NULL,
    probability   REAL    NOT NULL,
    alert         INTEGER NOT NULL,
    threshold     REAL    NOT NULL,
    model_version TEXT    NOT NULL,
    scored_at_ms  INTEGER NOT NULL,
    features      TEXT
);
CREATE INDEX IF NOT EXISTS predictions_time ON predictions (symbol, ts_ms);
CREATE INDEX IF NOT EXISTS predictions_ts ON predictions (ts_ms, model_version);
CREATE TABLE IF NOT EXISTS outcomes (
    symbol         TEXT    NOT NULL,
    ts_ms          INTEGER NOT NULL,
    horizon_s      INTEGER NOT NULL,
    label          INTEGER,
    void_reason    TEXT,
    source         TEXT    NOT NULL,
    verified_at_ms INTEGER NOT NULL,
    PRIMARY KEY (symbol, ts_ms, horizon_s)
);
CREATE INDEX IF NOT EXISTS outcomes_ts ON outcomes (ts_ms);
CREATE TRIGGER IF NOT EXISTS predictions_append_only BEFORE UPDATE ON predictions
BEGIN SELECT RAISE(ABORT, 'ledger is append-only'); END;
CREATE TRIGGER IF NOT EXISTS predictions_no_delete BEFORE DELETE ON predictions
BEGIN SELECT RAISE(ABORT, 'ledger is append-only'); END;
CREATE TRIGGER IF NOT EXISTS outcomes_append_only BEFORE UPDATE ON outcomes
BEGIN SELECT RAISE(ABORT, 'ledger is append-only'); END;
CREATE TRIGGER IF NOT EXISTS outcomes_no_delete BEFORE DELETE ON outcomes
BEGIN SELECT RAISE(ABORT, 'ledger is append-only'); END;
CREATE TABLE IF NOT EXISTS alert_events (
    alert_id       TEXT    NOT NULL,
    kind           TEXT    NOT NULL,
    ts_ms          INTEGER NOT NULL,
    symbol         TEXT    NOT NULL,
    tier           TEXT    NOT NULL,
    probability    REAL    NOT NULL,
    threshold      REAL    NOT NULL,
    model_version  TEXT    NOT NULL,
    drivers        TEXT,
    explain_method TEXT,
    PRIMARY KEY (alert_id, kind, ts_ms)
);
CREATE INDEX IF NOT EXISTS alert_events_ts ON alert_events (ts_ms);
CREATE TRIGGER IF NOT EXISTS alert_events_append_only BEFORE UPDATE ON alert_events
BEGIN SELECT RAISE(ABORT, 'ledger is append-only'); END;
CREATE TRIGGER IF NOT EXISTS alert_events_no_delete BEFORE DELETE ON alert_events
BEGIN SELECT RAISE(ABORT, 'ledger is append-only'); END;
"""

_JOINED = """
SELECT p.prediction_id, p.symbol, p.ts_ms, p.horizon_s, p.probability, p.alert, p.threshold,
       p.model_version, p.scored_at_ms, p.features, o.label, o.void_reason, o.verified_at_ms,
       o.symbol IS NOT NULL AS matured
FROM predictions p
LEFT JOIN outcomes o ON o.symbol = p.symbol AND o.ts_ms = p.ts_ms AND o.horizon_s = p.horizon_s
"""


def classify(alert: bool, label: int | None, matured: bool) -> str:
    if not matured:
        return "pending"
    if label is None:
        return "void"
    if alert:
        return "hit" if label == 1 else "false_alarm"
    return "miss" if label == 1 else "correct_negative"


@dataclass
class Scores:
    """Confusion table and probability scores over matured, non-void predictions."""

    hit: int = 0
    miss: int = 0
    false_alarm: int = 0
    correct_negative: int = 0
    void: int = 0
    pending: int = 0
    brier: float = math.nan
    base_rate: float = math.nan

    @property
    def scored(self) -> int:
        return self.hit + self.miss + self.false_alarm + self.correct_negative

    @property
    def precision(self) -> float:
        n = self.hit + self.false_alarm
        return self.hit / n if n else math.nan

    @property
    def recall(self) -> float:
        n = self.hit + self.miss
        return self.hit / n if n else math.nan

    def to_dict(self) -> dict:
        return {**asdict(self), "scored": self.scored, "precision": self.precision, "recall": self.recall}


class Ledger:
    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._local = threading.local()
        self._write_lock = threading.Lock()
        with closing(self._connect()) as db:
            # WAL: readers never block the writer, and the API and the live pipeline can both write
            # (a second writer waits up to the 30 s timeout instead of failing).
            db.execute("PRAGMA journal_mode=WAL")
            db.executescript(_SCHEMA)

    def _connect(self) -> sqlite3.Connection:
        """A new connection (callers that open their own must close it)."""
        db = sqlite3.connect(self.path, timeout=30)
        db.execute("PRAGMA synchronous=NORMAL")  # safe with WAL; a crash can lose only the last commit
        db.row_factory = sqlite3.Row
        return db

    def _db(self) -> sqlite3.Connection:
        """This thread's connection, opened once and kept (safe from FastAPI's pool and to_thread).

        A connection per call used to cost ~9 ms per write: closing the last connection to a WAL
        database checkpoints it and removes the WAL file. A kept one writes in ~0.2 ms, with the
        same commit per call.
        """
        db = getattr(self._local, "db", None)
        if db is None:
            db = self._local.db = self._connect()
        return db

    @contextmanager
    def _write(self) -> Iterator[sqlite3.Connection]:
        """One write transaction, one at a time per process.

        Threads that collide inside SQLite wait in its busy handler, which backs off in steps:
        under 8 writer threads, writes of 0.2 ms waited up to 1.5 s. A Python lock queues them
        instead, for the few microseconds each needs. (Another process, e.g. the API next to the
        live pipeline, can still meet one in SQLite; that is rare and covered by the timeout.)
        """
        with self._write_lock:
            db = self._db()
            with db:
                yield db

    def close(self) -> None:
        """Close this thread's connection (others close when their thread ends)."""
        db = getattr(self._local, "db", None)
        if db is not None:
            db.close()
            self._local.db = None

    # ---- writes (34.1, 34.3) -------------------------------------------------------------------
    def add_prediction(self, pred: StressPrediction, features: dict[str, float] | None = None) -> bool:
        """Store a prediction. Returns False if this ``prediction_id`` was already stored."""
        with self._write() as db:
            cur = db.execute(
                "INSERT OR IGNORE INTO predictions VALUES (?,?,?,?,?,?,?,?,?,?)",
                (pred.prediction_id, pred.symbol, pred.ts_ms, pred.horizon_s, pred.probability,
                 int(pred.alert), pred.threshold, pred.model_version, pred.scored_at_ms,
                 json.dumps(features) if features is not None else None),
            )
            return cur.rowcount == 1

    def add_predictions(self, preds: list[StressPrediction]) -> int:
        """Store many predictions in one transaction (no feature snapshots). Returns rows added."""
        with self._write() as db:
            cur = db.executemany(
                "INSERT OR IGNORE INTO predictions VALUES (?,?,?,?,?,?,?,?,?,?)",
                [(p.prediction_id, p.symbol, p.ts_ms, p.horizon_s, p.probability, int(p.alert),
                  p.threshold, p.model_version, p.scored_at_ms, None) for p in preds],
            )
            return cur.rowcount

    def add_many(
        self,
        predictions: list[tuple[StressPrediction, dict[str, float] | None]],
        outcomes: list[OutcomeLabel],
    ) -> tuple[int, int]:
        """Predictions (with feature snapshots) and outcomes in one transaction. Returns rows added."""
        with self._write() as db:
            before = db.total_changes
            db.executemany(
                "INSERT OR IGNORE INTO predictions VALUES (?,?,?,?,?,?,?,?,?,?)",
                [(p.prediction_id, p.symbol, p.ts_ms, p.horizon_s, p.probability, int(p.alert),
                  p.threshold, p.model_version, p.scored_at_ms,
                  json.dumps(f) if f is not None else None) for p, f in predictions],
            )
            added_p = db.total_changes - before
            db.executemany(
                "INSERT OR IGNORE INTO outcomes VALUES (?,?,?,?,?,?,?)",
                [(o.symbol, o.ts_ms, o.horizon_s, o.label, o.void_reason, o.source, o.verified_at_ms)
                 for o in outcomes],
            )
            return added_p, db.total_changes - before - added_p

    def add_alert_events(self, events: list[dict]) -> int:
        """Store alert episode events (``live/alerts.AlertEvent.to_dict()``). Replays are ignored."""
        with self._write() as db:
            before = db.total_changes
            db.executemany(
                "INSERT OR IGNORE INTO alert_events VALUES (?,?,?,?,?,?,?,?,?,?)",
                [(e["alert_id"], e["kind"], e["ts_ms"], e["symbol"], e["tier"], e["probability"],
                  e["threshold"], e["model_version"], json.dumps(e.get("drivers") or []),
                  e.get("explain_method")) for e in events],
            )
            return db.total_changes - before

    def alert_episodes(self, since_ms: int = 0, until_ms: int | None = None) -> list[dict]:
        """Alert episodes that started in ``[since_ms, until_ms)``, with their outcome.

        ``hit``: a verified stress onset label 1 lies in the episode's ticks. ``false_alarm``: the
        episode has closed, its ticks have all matured, and none was positive. Otherwise ``pending``.
        """
        until_ms = until_ms if until_ms is not None else 2**62
        with nullcontext(self._db()) as db:
            rows = db.execute("SELECT * FROM alert_events WHERE ts_ms >= ? ORDER BY ts_ms, rowid",
                              (since_ms,)).fetchall()
            matured_until = db.execute("SELECT MAX(ts_ms) FROM outcomes").fetchone()[0] or -1
            episodes: dict[str, dict] = {}
            for r in rows:
                ep = episodes.get(r["alert_id"])
                if ep is None:
                    if r["kind"] != "open" or r["ts_ms"] >= until_ms:
                        continue
                    ep = episodes[r["alert_id"]] = {
                        "alert_id": r["alert_id"], "symbol": r["symbol"], "model_version": r["model_version"],
                        "start_ms": r["ts_ms"], "end_ms": None, "tier": r["tier"], "tiers": [r["tier"]],
                        "peak_probability": r["probability"], "drivers": [], "explain_method": None}
                if r["kind"] == "escalate":
                    ep["tier"] = r["tier"]
                    ep["tiers"].append(r["tier"])
                if r["kind"] == "close":
                    ep["end_ms"] = r["ts_ms"]
                ep["peak_probability"] = max(ep["peak_probability"], r["probability"])
                drivers = json.loads(r["drivers"] or "[]")
                if drivers:
                    ep["drivers"], ep["explain_method"] = drivers, r["explain_method"]
            for ep in episodes.values():
                end = ep["end_ms"] if ep["end_ms"] is not None else 2**62
                hit = db.execute("SELECT 1 FROM outcomes WHERE ts_ms BETWEEN ? AND ? AND label = 1 LIMIT 1",
                                 (ep["start_ms"], end)).fetchone()
                if hit:
                    ep["outcome"] = "hit"
                elif ep["end_ms"] is not None and matured_until >= ep["end_ms"]:
                    ep["outcome"] = "false_alarm"
                else:
                    ep["outcome"] = "pending"
        return list(episodes.values())

    def add_outcome(self, outcome: OutcomeLabel) -> bool:
        """Store a verified outcome. The first outcome for a tick wins; replays are ignored."""
        with self._write() as db:
            cur = db.execute(
                "INSERT OR IGNORE INTO outcomes VALUES (?,?,?,?,?,?,?)",
                (outcome.symbol, outcome.ts_ms, outcome.horizon_s, outcome.label, outcome.void_reason,
                 outcome.source, outcome.verified_at_ms),
            )
            return cur.rowcount == 1

    def add_outcomes(self, outcomes: list[OutcomeLabel]) -> int:
        with self._write() as db:
            cur = db.executemany(
                "INSERT OR IGNORE INTO outcomes VALUES (?,?,?,?,?,?,?)",
                [(o.symbol, o.ts_ms, o.horizon_s, o.label, o.void_reason, o.source, o.verified_at_ms)
                 for o in outcomes],
            )
            return cur.rowcount

    # ---- reads (34.5, 34.6) --------------------------------------------------------------------
    def _rows(self, where: str = "", params: tuple = (), with_features: bool = True) -> list[dict]:
        query = _JOINED if with_features else _JOINED.replace("p.features,", "NULL AS features,")
        with nullcontext(self._db()) as db:
            rows = db.execute(f"{query} {where} ORDER BY p.ts_ms, p.prediction_id", params).fetchall()
        out = []
        for r in rows:
            d = dict(r)
            d["alert"], d["matured"] = bool(d["alert"]), bool(d["matured"])
            d["features"] = json.loads(d["features"]) if d["features"] else None
            d["result"] = classify(d["alert"], d["label"], d["matured"])
            out.append(d)
        return out

    def get(self, prediction_id: str) -> dict | None:
        rows = self._rows("WHERE p.prediction_id = ?", (prediction_id,))
        return rows[0] if rows else None

    def predictions(self, since_ms: int = 0, until_ms: int | None = None,
                    model_version: str | None = None, with_features: bool = True) -> list[dict]:
        """Joined prediction rows; ``with_features=False`` skips reading and parsing the snapshots."""
        clauses, params = ["p.ts_ms >= ?"], [since_ms]
        if until_ms is not None:
            clauses.append("p.ts_ms < ?")
            params.append(until_ms)
        if model_version is not None:
            clauses.append("p.model_version = ?")
            params.append(model_version)
        return self._rows("WHERE " + " AND ".join(clauses), tuple(params), with_features)

    def scores(self, since_ms: int = 0, until_ms: int | None = None,
               model_version: str | None = None) -> Scores:
        """Confusion table and Brier score for predictions made in ``[since_ms, until_ms)``."""
        s = Scores()
        sq_err, positives = 0.0, 0
        for r in self.predictions(since_ms, until_ms, model_version, with_features=False):
            setattr(s, r["result"], getattr(s, r["result"]) + 1)
            if r["result"] in ("pending", "void"):
                continue
            sq_err += (r["probability"] - r["label"]) ** 2
            positives += r["label"]
        if s.scored:
            s.brier = sq_err / s.scored
            s.base_rate = positives / s.scored
        return s
