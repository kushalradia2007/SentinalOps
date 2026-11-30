"""Anomaly detectors behind the model contract (chunks 27-29)."""

import joblib
import numpy as np
import pandas as pd
import pytest

pytest.importorskip("pyod")
pytest.importorskip("river")
pytest.importorskip("torch")

from sentinalops.config import get_domain_config  # noqa: E402
from sentinalops.models import get_recipe, model_name  # noqa: E402
from sentinalops.models.base import check_fitted  # noqa: E402
from sentinalops.models.common.detector_v1 import ScoreMap  # noqa: E402
from sentinalops.serving.model import ChampionModel  # noqa: E402
from sentinalops.simulator.heal_sim import market  # noqa: E402
from sentinalops.training.metrics import average_precision, latency_ms  # noqa: E402

CFG = get_domain_config()
NAMES = CFG.feature_names
T0 = 1_763_200_800_000
DETECTORS = ["zscore_v1", "iforest_v1", "ecod_v1", "copod_v1", "autoencoder_v1", "hst_v1"]


@pytest.fixture(scope="module")
def calm():
    return market([("calm", 100)], T0, seed=21)  # 6000 rows


@pytest.fixture(scope="module")
def mixed(calm):
    """Normal rows plus 60 injected anomalies: the book collapses and the spread blows out."""
    rng = np.random.default_rng(0)
    normal = market([("calm", 30)], T0 + 200 * 60_000, seed=22)
    bad = normal.sample(60, random_state=1).copy()
    for c in ("depth_top5", "bid_depth", "ask_depth"):
        bad[c] *= 0.15
    for c in [c for c in NAMES if c.startswith("depth_change_")]:
        bad[c] = -0.85 + rng.normal(0, 0.02, len(bad))
    bad["rel_spread"] *= 6
    bad["spread_change_60s"] = bad["rel_spread"] * 0.8
    out = pd.concat([normal.assign(injected=0), bad.assign(injected=1)], ignore_index=True)
    return out


@pytest.mark.parametrize("name", DETECTORS)
def test_detector_satisfies_contract_and_loads_in_champion_model(name, calm, tmp_path):
    model = get_recipe(name).fit(calm, CFG, seed=0)
    check_fitted(model, CFG)
    assert model_name(model) == name
    path = tmp_path / "m.joblib"
    joblib.dump(model, path)
    p, _ = ChampionModel(path, NAMES).predict({k: float(calm.iloc[0][k]) for k in NAMES})
    assert 0.0 < p < 1.0


@pytest.mark.parametrize("name", DETECTORS)
def test_detector_flags_injected_anomalies(name, calm, mixed):
    model = get_recipe(name).fit(calm, CFG, seed=0)
    p = model.predict_proba(mixed[NAMES])[:, 1]
    ap = average_precision(mixed["injected"].to_numpy(), p)
    base = mixed["injected"].mean()
    assert ap > 5 * base, f"{name}: AP {ap:.3f} vs base rate {base:.3f}"


@pytest.mark.parametrize("name", DETECTORS)
def test_detector_latency_is_reasonable(name, calm, tmp_path):
    path = tmp_path / "m.joblib"
    joblib.dump(get_recipe(name).fit(calm, CFG, seed=0), path)
    rows = [{k: float(v) for k, v in r.items()} for r in calm[NAMES].head(40).to_dict("records")]
    assert latency_ms(ChampionModel(path, NAMES), rows, n=100, warmup=10)["p99"] < 25


def test_score_map_is_monotone_without_clipping():
    m = ScoreMap().fit(np.linspace(0, 1, 500))
    s = m(np.array([-5.0, 0.5, 2.0, 50.0, 500.0]))
    assert np.all(np.diff(s) > 0) and np.all((s > 0) & (s <= 1))


def test_autoencoder_trains_on_calm_ticks_only_and_learns(calm):
    model = get_recipe("autoencoder_v1").fit(calm, CFG, seed=0)
    info = model.sentinal_fit_info_
    assert info["trained_rows"] == int((calm["label"] == 0).sum())
    assert info["loss_history"][-1] < info["loss_history"][0]
    assert "torch" not in type(model.detector.weights).__module__  # numpy weights only


def test_detectors_ignore_labels(calm):
    a = get_recipe("iforest_v1").fit(calm, CFG, seed=0)
    b = get_recipe("iforest_v1").fit(calm.assign(label=1 - calm["label"]), CFG, seed=0)
    X = calm[NAMES].head(200)
    np.testing.assert_allclose(a.predict_proba(X), b.predict_proba(X))


@pytest.mark.parametrize("name,cls", [("ecod_v1", "ECOD"), ("copod_v1", "COPOD")])
def test_fast_scoring_matches_pyod_row_by_row(name, cls, calm):
    """Each live tick is scored against the fixed reference exactly as PyOD scores a single row."""
    import importlib

    model = get_recipe(name).fit(calm, CFG, seed=0)
    det = model.detector
    pyod_cls = getattr(importlib.import_module(f"pyod.models.{cls.lower()}"), cls)
    ref = pyod_cls().fit(det.reference)
    rows = model.transform(calm.iloc[-50:])
    ours = det.score(rows)
    theirs = np.array([ref.decision_function(r[None, :])[0] for r in rows])
    np.testing.assert_allclose(ours, theirs, rtol=1e-9, atol=1e-9)
    assert model.sentinal_fit_info_["pyod_max_abs_diff"] < 1e-9


@pytest.mark.parametrize("name", ["ecod_v1", "copod_v1"])
def test_batch_scores_equal_one_at_a_time(name, calm):
    """PyOD folds a scored batch into its own ECDF; ours never does, so evaluation equals live."""
    model = get_recipe(name).fit(calm, CFG, seed=0)
    X = calm[NAMES].iloc[-200:]
    batch = model.predict_proba(X)[:, 1]
    single = np.array([model.predict_proba(X.iloc[[i]])[0, 1] for i in range(len(X))])
    np.testing.assert_allclose(batch, single, rtol=0, atol=1e-12)
