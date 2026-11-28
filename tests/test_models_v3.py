"""Platt-calibrated model generation: derived_v2, ArrayModelV2, gbm_v3, lgbm_v2, logit_v2."""

import joblib
import numpy as np
import pandas as pd
import pytest

from sentinalops.config import get_domain_config
from sentinalops.models import get_recipe, model_name
from sentinalops.models.base import check_fitted
from sentinalops.models.common import derived_v1, derived_v2
from sentinalops.models.common.array_model_v2 import MIN_CAL_EPISODES, count_episodes
from sentinalops.serving.model import ChampionModel
from sentinalops.simulator.heal_sim import market
from sentinalops.training.metrics import average_precision, roc_auc

CFG = get_domain_config()
NAMES = CFG.feature_names
T0 = 1_763_200_800_000
PLATT = ["gbm_v3", "lgbm_v2", "logit_v2"]


@pytest.fixture(scope="module")
def timed():
    return market([("calm", 120)], T0, seed=11)  # 7200 rows, ts_ms, ~3% positives scattered


# ---- derived_v2 -------------------------------------------------------------------------------------
def test_derived_v2_extends_v1_and_is_finite_on_zeros():
    X = np.zeros((4, len(NAMES)))
    Z = derived_v2.compute(X, NAMES)
    assert Z.shape == (4, len(derived_v2.NAMES)) and np.isfinite(Z).all()
    assert derived_v2.NAMES[: len(derived_v1.NAMES)] == derived_v1.NAMES
    assert {"vol_1s_vs_depth", "signed_flow_5s_vs_depth", "depth_accel_1s_5s", "abs_depth_imbalance"} <= set(
        derived_v2.NAMES)


def test_derived_v2_float32_matches_float64(timed):
    X = timed[NAMES].head(300)
    a = derived_v2.compute(X.to_numpy(np.float64), NAMES)
    b = derived_v2.compute(X.to_numpy(np.float32), NAMES)
    assert (X["rel_spread"] < 1e-6).all()
    np.testing.assert_allclose(b, a, rtol=1e-5, atol=1e-6)  # float32 inputs carry ~7 digits


# ---- episodes and the calibration guard ----------------------------------------------------------
def test_count_episodes_splits_on_gaps_longer_than_the_horizon():
    ts = T0 + 1000 * np.array([0, 1, 2, 40, 41, 100])
    y = np.array([1, 1, 1, 1, 1, 1])
    assert count_episodes(ts, y, 30_000) == 3
    assert count_episodes(ts, np.zeros(6), 30_000) == 0


def test_one_long_episode_does_not_calibrate_but_many_do(timed):
    n = len(timed)
    one = timed.copy()  # the recording's own labels, but the calibration slice keeps one burst only
    one.loc[one.index[int(n * 0.75):], "label"] = 0
    one.loc[one.index[n - 400:n - 375], "label"] = 1  # 25 positive ticks within 25 s: one episode
    m1 = get_recipe("logit_v2").fit(one, CFG)
    m2 = get_recipe("logit_v2").fit(timed, CFG)  # natural labels: positives spread over many episodes
    assert m2.sentinal_fit_info_["episodes"] >= MIN_CAL_EPISODES
    assert m1.sentinal_fit_info_["calibrated"] is False and "episodes" in m1.sentinal_fit_info_["reason"]
    assert m1.sentinal_fit_info_["method"] == "platt" and m1.sentinal_fit_info_["episodes"] == 1
    assert m2.sentinal_fit_info_["calibrated"] is True, m2.sentinal_fit_info_


def test_no_timestamps_falls_back(timed):
    m = get_recipe("gbm_v3").fit(timed.drop(columns=["ts_ms"]), CFG)
    assert m.sentinal_fit_info_["calibrated"] is False and "ts_ms" in m.sentinal_fit_info_["reason"]
    assert "calibrated" not in m.sentinal_model_params_


# ---- the new packages -----------------------------------------------------------------------------
@pytest.mark.parametrize("name", PLATT)
def test_platt_recipes_satisfy_contract_and_load_in_champion_model(name, timed, tmp_path):
    model = get_recipe(name).fit(timed, CFG, seed=0)
    check_fitted(model, CFG)
    assert model_name(model) == name
    path = tmp_path / "m.joblib"
    joblib.dump(model, path)
    p, _ = ChampionModel(path, NAMES).predict({k: float(timed.iloc[3][k]) for k in NAMES})
    assert 0.0 <= p <= 1.0


@pytest.mark.parametrize("name", PLATT)
def test_platt_calibration_preserves_ranking(name, timed):
    model = get_recipe(name).fit(timed, CFG, seed=0)
    assert model.sentinal_fit_info_["calibrated"] is True, model.sentinal_fit_info_
    assert model.calibrator.slope > 0
    X, y = timed[NAMES], timed["label"].to_numpy()
    raw = model.estimator.predict_proba(model.transform(X))[:, 1]
    cal = model.predict_proba(X)[:, 1]
    assert average_precision(y, cal) == pytest.approx(average_precision(y, raw), abs=1e-12)
    assert roc_auc(y, cal) == pytest.approx(roc_auc(y, raw), abs=1e-12)


def test_logit_v2_is_not_class_weighted(timed):
    est = get_recipe("logit_v2").fit(timed, CFG).estimator
    assert est[-1].get_params()["class_weight"] is None and est[-1].get_params()["C"] == 0.5


def test_gbm_v3_has_no_random_internal_split(timed):
    est = get_recipe("gbm_v3").fit(timed, CFG).estimator
    assert est.get_params()["early_stopping"] is False and est.get_params()["min_samples_leaf"] == 200


def test_lgbm_v2_predicts_single_threaded_and_fit_threads_follow_omp(timed, monkeypatch):
    from sentinalops.models.lgbm_v2 import fit_threads

    assert get_recipe("lgbm_v2").fit(timed, CFG).estimator.get_params()["n_jobs"] == 1
    monkeypatch.setenv("OMP_NUM_THREADS", "1")
    assert fit_threads() == 1
    monkeypatch.delenv("OMP_NUM_THREADS")
    assert fit_threads() == -1


@pytest.mark.parametrize("name", PLATT)
def test_platt_latency_is_reasonable(name, timed, tmp_path):
    from sentinalops.training.metrics import latency_ms

    path = tmp_path / "m.joblib"
    joblib.dump(get_recipe(name).fit(timed, CFG), path)
    rows = [{k: float(v) for k, v in r.items()} for r in timed[NAMES].head(50).to_dict("records")]
    assert latency_ms(ChampionModel(path, NAMES), rows, n=200, warmup=20)["p99"] < 25


def test_platt_never_inverts_rankings():
    from sentinalops.models.common.array_model_v2 import PlattCalibrator

    p = np.linspace(0.01, 0.99, 200)
    y = (p < 0.3).astype(int)  # an estimator whose scores are upside down
    cal = PlattCalibrator().fit(p, y)
    assert cal.slope <= 0 and not cal.usable


def test_one_row_dataframe(timed):
    m = get_recipe("lgbm_v2").fit(timed, CFG)
    assert m.predict_proba(pd.DataFrame([timed.iloc[1][NAMES].to_dict()])).shape == (1, 2)
