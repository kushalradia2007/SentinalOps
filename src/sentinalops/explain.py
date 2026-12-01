"""Why did this tick alert? SHAP attributions for any model package (chunk 35).

- **Tree models** (gradient boosting, LightGBM): exact ``shap.TreeExplainer``.
- **Linear models** (the logistic packages): exact ``shap.LinearExplainer`` against recent background
  rows.
- **Anything else** (the anomaly detectors): ``shap.PermutationExplainer`` on the model's own
  ``predict_proba``, with recent live ticks as the background.

Tree and linear attributions are in the model's raw output space (log-odds), before calibration;
calibration is monotone, so the ranking of drivers is the same. Inside the ArrayModel shells they
cover the 34 inputs plus the derived features, named as such. ``describe`` turns each driver into
plain words ("depth_change_30s = -0.62: book thinning (raises risk)").

Needs the ``[explain]`` extra (``shap``). Without it, ``explain`` returns ``method="unavailable"``.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field

import numpy as np
import pandas as pd

PERMUTATION_BACKGROUND = 50


@dataclass
class Explanation:
    method: str  # tree | linear | permutation | unavailable | failed
    base_value: float = 0.0
    drivers: list[dict] = field(default_factory=list)

    def to_dict(self) -> dict:
        return asdict(self)


# ---- plain language ---------------------------------------------------------------------------------
_FAMILIES = [  # (prefixes, phrase if value < 0, phrase if value >= 0)
    (("depth_change", "depth_accel"), "book thinning", "book refilling"),
    (("depth_top5", "bid_depth", "ask_depth", "log_depth_top5"), "depth level", "depth level"),
    (("rel_spread", "spread_change"), "spread tightening", "spread widening"),
    (("trade_intensity", "intensity_"), "quiet trading", "trading burst"),
    (("trade_volume", "vol_1s_vs_depth", "vol_5s_vs_depth"), "light volume", "heavy volume against the book"),
    (("trade_imbalance", "signed_flow", "abs_trade_imbalance"), "one-sided selling", "one-sided buying"),
    (("realized_vol", "vol_"), "volatility falling", "volatility rising"),
    (("depth_imbalance", "l1_imbalance", "l1_vs_top5_imb", "abs_depth_imbalance", "log_bid_ask"),
     "ask-heavy book", "bid-heavy book"),
    (("mid_return", "return_"), "price falling", "price rising"),
]


def describe(feature: str, value: float, contribution: float) -> str:
    phrase = feature
    for prefixes, neg, pos in _FAMILIES:
        if feature.startswith(prefixes):
            phrase = neg if value < 0 else pos
            break
    effect = "raises" if contribution > 0 else "lowers"
    return f"{feature} = {value:.3g}: {phrase} ({effect} risk)"


# ---- explainers --------------------------------------------------------------------------------------
def _labels(model, width: int, names: list[str]) -> list[str]:
    if width == len(names):
        return list(names)
    from sentinalops.models.common import derived_v1, derived_v2

    for d in (derived_v2, derived_v1):
        if width == len(names) + len(d.NAMES):
            return list(names) + list(d.NAMES)
    return list(names) + [f"derived_{i}" for i in range(width - len(names))]


def _positive_class(values, base):
    v = values[1] if isinstance(values, list) else values
    v = np.asarray(v)
    if v.ndim == 3:
        v = v[:, :, 1]
    b = np.ravel(np.asarray(base, dtype=float))
    return v.reshape(len(v), -1), float(b[-1]) if b.size else 0.0


def _top(labels, values, contrib, top_k) -> list[dict]:
    order = np.argsort(-np.abs(contrib))[:top_k]
    return [{"feature": labels[i], "value": float(values[i]), "contribution": float(contrib[i]),
             "text": describe(labels[i], float(values[i]), float(contrib[i]))} for i in order]


def explain(model, features: dict, background: list[dict] | None = None, top_k: int = 3) -> Explanation:
    """Top ``top_k`` drivers of ``model``'s score for one feature tick."""
    try:
        import shap
    except ImportError:
        return Explanation("unavailable")
    names = [str(n) for n in model.feature_names_in_]
    row = pd.DataFrame([[features[n] for n in names]], columns=names)
    bg = pd.DataFrame([[b[n] for n in names] for b in (background or [])], columns=names)
    inner = getattr(model, "estimator", None)
    transform = getattr(model, "transform", None)
    try:
        if inner is None and type(model).__name__ in ("HistGradientBoostingClassifier", "LGBMClassifier"):
            ex = shap.TreeExplainer(model)
            sv, base = _positive_class(ex.shap_values(row), ex.expected_value)
            return Explanation("tree", base, _top(names, row.to_numpy()[0], sv[0], top_k))
        if inner is not None and transform is not None and not hasattr(model, "score_map"):
            Z = transform(row)
            labels = _labels(model, Z.shape[1], names)
            if type(inner).__name__ in ("HistGradientBoostingClassifier", "LGBMClassifier"):
                ex = shap.TreeExplainer(inner)
                sv, base = _positive_class(ex.shap_values(Z), ex.expected_value)
                return Explanation("tree", base, _top(labels, Z[0], sv[0], top_k))
            if hasattr(inner, "steps") and type(inner.steps[-1][1]).__name__ == "LogisticRegression":
                scaler, lr = inner[:-1], inner.steps[-1][1]
                Zs = scaler.transform(Z)
                bgs = scaler.transform(transform(bg)) if len(bg) else np.zeros((1, Z.shape[1]))
                ex = shap.LinearExplainer(lr, bgs)
                sv, base = _positive_class(ex.shap_values(Zs), ex.expected_value)
                return Explanation("linear", base, _top(labels, Z[0], sv[0], top_k))
        # model-agnostic: permutation SHAP on the probability, against recent live ticks
        if len(bg) == 0:
            return Explanation("unavailable")
        bga = bg.sample(min(len(bg), PERMUTATION_BACKGROUND), random_state=0).to_numpy()

        def f(A):
            return model.predict_proba(pd.DataFrame(A, columns=names))[:, 1]

        ex = shap.PermutationExplainer(f, bga)
        res = ex(row.to_numpy(), max_evals=max(500, 2 * len(names) + 1), silent=True)
        sv, base = _positive_class(res.values, res.base_values)
        return Explanation("permutation", base, _top(names, row.to_numpy()[0], sv[0], top_k))
    except Exception as e:  # noqa: BLE001 - an explanation must never break alerting
        return Explanation("failed", drivers=[{"feature": "error", "value": 0.0, "contribution": 0.0,
                                               "text": repr(e)[:200]}])
