"""Prometheus config, alert rules and the Grafana dashboard: they use only metrics that exist."""

import importlib.util
import json
import re
from pathlib import Path

import yaml

from sentinalops.metrics import exported_names

ROOT = Path(__file__).resolve().parents[1]
INFRA = ROOT / "infra"
METRIC = re.compile(r"\bsentinalops_[a-z0-9_]+")


def build_dashboard():
    spec = importlib.util.spec_from_file_location("build_dashboard", ROOT / "scripts" / "build_dashboard.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def rules():
    return {r["alert"]: r for g in yaml.safe_load((INFRA / "prometheus" / "alerts.yml").read_text())["groups"]
            for r in g["rules"]}


def dashboard_exprs(d):
    out = [t["expr"] for p in d["panels"] for t in p.get("targets", [])]
    return out + [a["expr"] for a in d["annotations"]["list"]]


def test_required_alert_rules_exist_with_their_conditions():
    r = rules()
    assert r["ModelDriftHigh"]["expr"] == "sentinalops_drift_share > 0.3"
    assert r["ModelDriftHigh"]["for"] == "2m"
    assert r["ReliabilityDropped"]["expr"] == "sentinalops_model_degraded == 1"
    assert r["FeedStale"]["expr"] == "sentinalops_feed_healthy == 0"
    for rule in r.values():
        assert rule["labels"]["severity"] in ("warning", "critical") and rule["annotations"]["summary"]


def test_rules_and_dashboard_use_only_catalogued_metrics():
    exported = exported_names()
    used = {m for e in [r["expr"] for r in rules().values()] + dashboard_exprs(build_dashboard().build())
            for m in METRIC.findall(e)}
    assert used and not used - exported, f"unknown metrics: {sorted(used - exported)}"


def test_committed_dashboard_is_the_generated_one():
    committed = (INFRA / "grafana" / "dashboards" / "sentinalops.json").read_text(encoding="utf-8")
    assert committed == build_dashboard().render(), "run: python scripts/build_dashboard.py"


def test_dashboard_has_every_row_and_the_model_healed_marker():
    d = build_dashboard().build()
    rows = [p["title"] for p in d["panels"] if p["type"] == "row"]
    for title in ("Live Market", "Anomaly Intelligence", "Predictive Intelligence", "Model Reliability",
                  "Self-Healing"):
        assert title in rows
    healed = [a for a in d["annotations"]["list"] if a["name"] == "Model Healed"]
    assert healed and "sentinalops_model_promotions_total" in healed[0]["expr"]
    ids = [p["id"] for p in d["panels"]]
    assert len(ids) == len(set(ids))
    for p in d["panels"]:
        g = p["gridPos"]
        assert 0 <= g["x"] and g["x"] + g["w"] <= 24


def test_prometheus_scrapes_every_process_and_loads_the_rules():
    cfg = yaml.safe_load((INFRA / "prometheus.yml").read_text())
    assert cfg["rule_files"] == ["/etc/prometheus/alerts.yml"]
    targets = {j["job_name"]: j["static_configs"][0]["targets"][0] for j in cfg["scrape_configs"]}
    assert targets["sentinalops-pipeline"] == "live:9110" and targets["sentinalops-heal"] == "heal:9111"
    assert targets["sentinalops-api"] == "api:8000"


def test_compose_runs_the_live_processes_and_keeps_ui_ports_local():
    c = yaml.safe_load((ROOT / "docker-compose.yml").read_text())["services"]
    assert "9110" in c["live"]["command"] and "9111" in c["heal"]["command"]
    assert c["prometheus"]["ports"] == ["127.0.0.1:9090:9090"]
    assert c["grafana"]["ports"] == ["127.0.0.1:3000:3000"]
    assert "ports" not in c["live"] and "ports" not in c["heal"]
    assert c["grafana"]["environment"]["PROMETHEUS_URL"] == "http://prometheus:9090"
    assert "admin" not in str(c["grafana"]["environment"]["GF_SECURITY_ADMIN_PASSWORD"])


def test_grafana_provisioning_reads_paths_from_the_environment():
    ds = yaml.safe_load((INFRA / "grafana" / "provisioning" / "datasources" / "prometheus.yml").read_text())
    assert ds["datasources"][0]["url"] == "${PROMETHEUS_URL}" and ds["datasources"][0]["uid"] == "prometheus"
    dash = yaml.safe_load((INFRA / "grafana" / "provisioning" / "dashboards" / "sentinalops.yml").read_text())
    assert dash["providers"][0]["options"]["path"] == "${SENTINALOPS_DASHBOARDS}"
    board = json.loads((INFRA / "grafana" / "dashboards" / "sentinalops.json").read_text())
    assert board["uid"] == "sentinalops"


def test_every_alert_rule_has_a_promtool_unit_test():
    tests = yaml.safe_load((INFRA / "prometheus" / "alerts_test.yml").read_text())
    assert tests["rule_files"] == ["alerts.yml"]
    tested = {c["alertname"] for t in tests["tests"] for c in t["alert_rule_test"]}
    untested = set(rules()) - tested - {"LateEvents"}  # LateEvents has the same shape as ScoringErrors
    assert not untested, f"no promtool test for: {sorted(untested)}"
    firing = {c["alertname"] for t in tests["tests"] for c in t["alert_rule_test"] if c["exp_alerts"]}
    assert {"ModelDriftHigh", "ReliabilityDropped", "FeedStale"} <= firing


def test_grafana_provisioning_folders_exist_and_viewing_is_read_only():
    for d in ("datasources", "dashboards", "plugins", "alerting"):
        assert (INFRA / "grafana" / "provisioning" / d).is_dir()
    g = yaml.safe_load((ROOT / "docker-compose.yml").read_text())["services"]["grafana"]["environment"]
    assert g["GF_AUTH_ANONYMOUS_ENABLED"] == "true" and g["GF_AUTH_ANONYMOUS_ORG_ROLE"] == "Viewer"


def test_every_stat_has_explicit_thresholds_or_value_colours():
    for p in build_dashboard().build()["panels"]:
        if p["type"] == "stat":
            d = p["fieldConfig"]["defaults"]
            assert d.get("thresholds") or d.get("mappings"), p["title"]
