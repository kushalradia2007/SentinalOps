# ruff: noqa: E501 - PromQL queries read best on one line
"""Build the Grafana dashboard JSON (chunk 41) from a short description.

    python scripts/build_dashboard.py      # writes infra/grafana/dashboards/sentinalops.json

The JSON is committed and provisioned; ``tests/test_monitoring_files.py`` checks it equals this
script's output and uses only metrics from ``sentinalops.metrics.CATALOG``.
"""

from __future__ import annotations

import json
from pathlib import Path

OUT = Path(__file__).resolve().parents[1] / "infra" / "grafana" / "dashboards" / "sentinalops.json"
DS = {"type": "prometheus", "uid": "prometheus"}
WIDTH = 24


def target(expr: str, legend: str = "", ref: str = "A") -> dict:
    return {"datasource": DS, "expr": expr, "legendFormat": legend, "refId": ref, "range": True}


def panel(title: str, exprs: list[tuple[str, str]], kind: str = "timeseries", unit: str = "short",
          width: int = 8, height: int = 7, description: str = "", **field) -> dict:
    defaults = {"unit": unit, **field}
    return {"type": kind, "title": title, "description": description, "datasource": DS,
            "targets": [target(e, legend, chr(ord("A") + i)) for i, (e, legend) in enumerate(exprs)],
            "fieldConfig": {"defaults": defaults, "overrides": []},
            "options": {"legend": {"displayMode": "list", "placement": "bottom", "showLegend": True},
                        "tooltip": {"mode": "multi", "sort": "none"}} if kind == "timeseries" else
                       {"reduceOptions": {"calcs": ["lastNotNull"], "fields": "", "values": False},
                        "colorMode": "background", "graphMode": "none", "textMode": "auto"},
            "_size": (width, height)}


def thresholds(*steps: tuple[float | None, str]) -> dict:
    return {"mode": "absolute", "steps": [{"value": v, "color": c} for v, c in steps]}


def stat(title: str, expr: str, legend: str = "", unit: str = "short", mappings=None, steps=None,
         width: int = 4, description: str = "", text: str = "auto", decimals: int | None = None) -> dict:
    p = panel(title, [(expr, legend)], "stat", unit, width, 5, description)
    p["options"]["textMode"] = text  # "name" shows the legend (e.g. a version label) instead of the value
    if decimals is not None:
        p["fieldConfig"]["defaults"]["decimals"] = decimals
    if mappings:
        p["fieldConfig"]["defaults"]["mappings"] = mappings
    # Without explicit steps Grafana colours a stat red above 80 (so 100 trades/s would look like an
    # incident): a plain value gets one neutral colour instead.
    p["fieldConfig"]["defaults"]["thresholds"] = thresholds(*(steps or ((None, "blue"),)))
    return p


def value_map(pairs: dict[str, tuple[str, str]]) -> list[dict]:
    return [{"type": "value", "options": {k: {"text": text, "color": color, "index": i}
                                          for i, (k, (text, color)) in enumerate(pairs.items())}}]


ROWS: list[tuple[str, list[dict]]] = [
    ("Live Market", [
        stat("Feed", "sentinalops_feed_healthy", unit="none",
             mappings=value_map({"1": ("healthy", "green"), "0": ("STALE", "red")}),
             description="Fresh events and the last tick had valid features (else predictions are suspended)"),
        stat("Last event", "sentinalops_feed_last_event_age_seconds", unit="s",
             steps=((None, "green"), (3, "orange"), (10, "red"))),
        stat("Exchange to receive lag", "sentinalops_feed_lag_seconds", unit="s",
             steps=((None, "green"), (1, "orange"), (3, "red"))),
        stat("Trades / s", "sentinalops_market_trades_per_second", unit="short", width=4),
        stat("Relative spread", "sentinalops_market_rel_spread * 10000", unit="suffix: bp", width=4, decimals=3),
        stat("Depth imbalance", "sentinalops_market_depth_imbalance", unit="none", width=4),
        panel("Trades per second", [("sentinalops_market_trades_per_second", "trades/s")]),
        panel("Top-5 depth (BTC)", [("sentinalops_market_bid_depth", "bid"),
                                     ("sentinalops_market_ask_depth", "ask"),
                                     ("sentinalops_market_depth_top5", "both")]),
        panel("Spread and imbalance", [("sentinalops_market_rel_spread * 10000", "spread (bp)"),
                                        ("sentinalops_market_depth_imbalance", "depth imbalance")]),
    ]),
    ("Anomaly Intelligence", [
        panel("Anomaly score (zscore_v1)", [("sentinalops_anomaly_score_last", "score")], width=12,
              unit="none", min=0, max=1,
              description="Mean absolute z-score of six liquidity features vs training, mapped to 0-1"),
        stat("Alert severity", "sentinalops_alert_severity", unit="none", width=4,
             mappings=value_map({"0": ("none", "green"), "1": ("watch", "yellow"),
                                 "2": ("warning", "orange"), "3": ("critical", "red")})),
        panel("Alert episodes opened (per hour)", [('increase(sentinalops_alert_events_total{kind="open"}[1h])',
                                                    "opened")], width=8, unit="short"),
        panel("Anomaly score distribution", [
            ("histogram_quantile(0.5, sum(rate(sentinalops_anomaly_score_bucket[10m])) by (le))", "p50"),
            ("histogram_quantile(0.99, sum(rate(sentinalops_anomaly_score_bucket[10m])) by (le))", "p99")],
              width=12, unit="none"),
        panel("Live drift detections (ADWIN, per hour)",
              [("increase(sentinalops_drift_detections_total[1h])", "{{stream}}")], width=12),
    ]),
    ("Predictive Intelligence", [
        panel("Stress probability, 30 s ahead", [
            ('sentinalops_stress_probability_last{role="champion"}', "champion"),
            ('sentinalops_stress_probability_last{role="shadow"}', "shadow"),
            ("sentinalops_alert_tier_threshold", "{{tier}} threshold"),
            ("sentinalops_alert_threshold", "fixed threshold")], width=16, unit="percentunit", min=0,
              description="Tier thresholds are quantiles of recent scores (alert budget); the fixed line is the ledger's"),
        panel("Probability distribution", [
            ('histogram_quantile(0.5, sum(rate(sentinalops_stress_probability_bucket{role="champion"}[10m])) by (le))',
             "p50"),
            ('histogram_quantile(0.99, sum(rate(sentinalops_stress_probability_bucket{role="champion"}[10m])) by (le))',
             "p99")], width=8, unit="percentunit"),
        panel("Tick to prediction published", [
            ("histogram_quantile(0.5, sum(rate(sentinalops_tick_publish_delay_seconds_bucket[5m])) by (le))", "p50"),
            ("histogram_quantile(0.99, sum(rate(sentinalops_tick_publish_delay_seconds_bucket[5m])) by (le))", "p99")],
              width=12, unit="s", description="Includes the 500 ms allowance for late events"),
        panel("Predictions per second", [("sum(rate(sentinalops_predictions_total[1m])) by (role)", "{{role}}")],
              width=12, unit="short"),
    ]),
    ("Model Reliability", [
        panel("Live AP: champion vs persistence baseline",
              [("sentinalops_live_ap", "{{model}} {{version}}"), ("sentinalops_live_base_rate", "base rate"),
               ("sentinalops_champion_reference_ap", "champion reference")], width=12, unit="none", min=0,
              description="Matured predictions in the heal metrics window; NaN when it holds no stress event"),
        panel("Precision and recall at the 1% alert budget",
              [("sentinalops_live_precision", "precision {{model}}"), ("sentinalops_live_recall", "recall {{model}}")],
              width=12, unit="percentunit", min=0, max=1),
        panel("False alarms per hour (1% budget)", [("sentinalops_live_false_alarms_per_hour", "{{model}}")],
              width=8),
        panel("Brier score", [("sentinalops_live_brier", "{{model}}")], width=8, unit="none"),
        panel("Matured samples in the window", [("sentinalops_live_samples", "samples"),
                                                 ("sentinalops_live_positives", "stress")], width=8),
    ]),
    ("Self-Healing", [
        stat("Reliability", "sentinalops_model_degraded", unit="none",
             mappings=value_map({"0": ("healthy", "green"), "1": ("DEGRADED", "red")})),
        stat("Champion", 'sentinalops_model_info{job="sentinalops-heal", role="champion"}', legend="{{version}}",
             unit="none", text="name", description="The registry's champion version"),
        stat("Promotions", "sentinalops_model_promotions_total", unit="none"),
        stat("Rollbacks", "sentinalops_model_rollbacks_total", unit="none",
             steps=((None, "green"), (1, "orange"))),
        stat("Feature drift (Evidently)", "sentinalops_drift_share", unit="percentunit",
             steps=((None, "green"), (0.15, "orange"), (0.3, "red"))),
        stat("Matured labels", "sentinalops_matured_labels", unit="short"),
        panel("Retrains and gate decisions", [("sentinalops_heal_attempts_total", "retrains"),
                                              ("sentinalops_heal_rejections_total", "rejected"),
                                              ("sentinalops_model_promotions_total", "promotions"),
                                              ("sentinalops_model_rollbacks_total", "rollbacks")], width=12),
        panel("Heal loop: seconds since the last cycle",
              [("time() - sentinalops_heal_last_cycle_timestamp_seconds", "age")], width=12, unit="s"),
    ]),
    ("Serving and Pipeline Health", [
        panel("API requests per second", [("sum(rate(sentinalops_http_requests_total[1m])) by (route, status)",
                                           "{{route}} {{status}}")], width=8),
        panel("API latency p99", [("histogram_quantile(0.99, sum(rate(sentinalops_http_request_duration_seconds_bucket[5m]))"
                                   " by (le, route))", "{{route}}")], width=8, unit="s"),
        panel("Errors and drops (per 5 min)", [
            ("increase(sentinalops_scoring_errors_total[5m])", "scoring"),
            ("increase(sentinalops_ledger_errors_total[5m])", "ledger"),
            ("increase(sentinalops_worker_errors_total[5m])", "worker"),
            ("sum(increase(sentinalops_late_events_total[5m]))", "late events"),
            ("sum(increase(sentinalops_bus_drops_total[5m]))", "bus drops"),
            ("increase(sentinalops_feature_store_errors_total[5m])", "feature store"),
            ("increase(sentinalops_feed_reconnects_total[5m])", "reconnects")], width=8),
        panel("Events per second", [("sum(rate(sentinalops_events_total[1m])) by (stream)", "{{stream}}")],
              width=12),
        panel("Ticks: valid vs suspended", [("sum(rate(sentinalops_ticks_total[1m])) by (state)", "{{state}}")],
              width=12),
    ]),
]


def build() -> dict:
    panels, y, pid = [], 0, 1
    for title, row in ROWS:
        panels.append({"type": "row", "title": title, "collapsed": False, "id": pid,
                       "gridPos": {"x": 0, "y": y, "w": WIDTH, "h": 1}, "panels": []})
        pid, y, x, line_h = pid + 1, y + 1, 0, 0
        for p in row:
            w, h = p.pop("_size")
            if x + w > WIDTH:
                x, y, line_h = 0, y + line_h, 0
            p["gridPos"], p["id"] = {"x": x, "y": y, "w": w, "h": h}, pid
            panels.append(p)
            pid, x, line_h = pid + 1, x + w, max(line_h, h)
        y += line_h
    return {
        "uid": "sentinalops", "title": "SentinalOps: Liquidity Intelligence", "editable": False,
        "tags": ["sentinalops"], "timezone": "utc", "schemaVersion": 39, "version": 1,
        "refresh": "10s", "time": {"from": "now-3h", "to": "now"},
        "annotations": {"list": [
            {"name": "Model Healed", "enable": True, "iconColor": "green", "datasource": DS,
             "expr": "changes(sentinalops_model_promotions_total[1m]) > 0", "step": "30s",
             "titleFormat": "Model Healed", "textFormat": "A new champion was promoted"},
            {"name": "Rollback", "enable": True, "iconColor": "red", "datasource": DS,
             "expr": "changes(sentinalops_model_rollbacks_total[1m]) > 0", "step": "30s",
             "titleFormat": "Rollback", "textFormat": "The previous champion was restored"},
        ]},
        "panels": panels,
    }


def render() -> str:
    return json.dumps(build(), indent=1) + "\n"


if __name__ == "__main__":
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(render(), encoding="utf-8", newline="\n")
    print(f"wrote {OUT}")
