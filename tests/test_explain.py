"""SHAP explanations of alerts: exact for trees and linear models, permutation otherwise."""

import numpy as np
import pandas as pd
import pytest

shap = pytest.importorskip("shap")

from sentinalops.config import get_domain_config  # noqa: E402
from sentinalops.explain import describe, explain  # noqa: E402
from sentinalops.models import get_recipe  # noqa: E402
from sentinalops.simulator.heal_sim import market  # noqa: E402

CFG = get_domain_config()
NAMES = CFG.feature_names
T0 = 1_763_200_800_000


@pytest.fixture(scope="module")
def data():
    return market([("calm", 120)], T0, seed=31)


def row(df, i):
    return {k: float(df.iloc[i][k]) for k in NAMES}


def background(df, n=60):
    return [row(df, i) for i in range(0, n * 10, 10)]


def raw_output(model, features):
    """The model's own raw score (log-odds for trees and logistic), before any calibration."""
    est = getattr(model, "estimator", model)
    frame = pd.DataFrame([features])[NAMES]
    X = model.transform(frame) if hasattr(model, "transform") else frame
    if hasattr(est, "decision_function"):
        return float(np.ravel(est.decision_function(X))[0])
    return float(np.ravel(est.predict(X, raw_score=True))[0])


@pytest.mark.parametrize("name,method", [("gbm_v1", "tree"), ("gbm_v3", "tree"), ("lgbm_v2", "tree"),
                                         ("logit_v2", "linear")])
def test_exact_shap_adds_up_to_the_raw_output(name, method, data):
    model = get_recipe(name).fit(data, CFG, seed=0)
    x = row(data, -5)
    e = explain(model, x, background(data), top_k=50)
    assert e.method == method
    total = e.base_value + sum(d["contribution"] for d in e.drivers)
    assert total == pytest.approx(raw_output(model, x), abs=1e-4)


def test_top_k_sorted_by_impact(data):
    model = get_recipe("gbm_v3").fit(data, CFG, seed=0)
    e = explain(model, row(data, 10), background(data), top_k=3)
    mags = [abs(d["contribution"]) for d in e.drivers]
    assert len(e.drivers) == 3 and mags == sorted(mags, reverse=True)
    assert all(d["text"] for d in e.drivers)


def test_permutation_for_a_detector(data):
    pytest.importorskip("pyod")
    model = get_recipe("ecod_v1").fit(data, CFG, seed=0)
    e = explain(model, row(data, 50), background(data), top_k=3)
    assert e.method == "permutation" and len(e.drivers) == 3
    assert all(d["feature"] in NAMES for d in e.drivers)


def test_unavailable_without_shap(data, monkeypatch):
    import sys

    model = get_recipe("gbm_v3").fit(data, CFG, seed=0)
    monkeypatch.setitem(sys.modules, "shap", None)
    e = explain(model, row(data, 1), background(data))
    assert e.method == "unavailable" and e.drivers == []


@pytest.mark.parametrize("feature,value,contribution,words", [
    ("depth_change_30s", -0.6, 1.2, "book thinning"),
    ("rel_spread", 4e-7, 0.4, "spread"),
    ("trade_intensity_1s", 40.0, 0.3, "trading"),
    ("depth_imbalance", -0.5, 0.2, "ask-heavy"),
])
def test_plain_language(feature, value, contribution, words):
    text = describe(feature, value, contribution)
    assert words in text and "raises" in text
