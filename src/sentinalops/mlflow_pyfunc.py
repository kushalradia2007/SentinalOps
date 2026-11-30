"""The MLflow wrapper for SentinalOps models (imported only when MLflow is installed).

Any model package's fitted model (a joblib file) becomes an MLflow pyfunc model whose ``predict``
returns the stress probability, so every recipe can be logged, registered and loaded the same way.
"""

from __future__ import annotations

import joblib
import mlflow.pyfunc


class SentinalPyfunc(mlflow.pyfunc.PythonModel):
    def load_context(self, context) -> None:
        self.model = joblib.load(context.artifacts["model"])

    def predict(self, context, model_input, params=None):
        return self.model.predict_proba(model_input)[:, 1]
