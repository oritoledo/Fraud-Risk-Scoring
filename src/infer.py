from __future__ import annotations

import json

import joblib
import numpy as np
import pandas as pd

from src.config import (
    DATA_PATH,
    FEATURE_COLUMNS,
    MODEL_PATH,
    SCALER_PATH,
    THRESHOLD_PATH,
)
from src.data import load_data


class FraudInference:
    def __init__(self) -> None:
        self.model = joblib.load(MODEL_PATH)
        self.scaler = joblib.load(SCALER_PATH)
        self.threshold = 0.5
        if THRESHOLD_PATH.exists():
            with open(THRESHOLD_PATH, "r", encoding="utf-8") as f:
                self.threshold = float(json.load(f).get("threshold", 0.5))

    def _prepare_features(self, X: pd.DataFrame):
        missing = [c for c in FEATURE_COLUMNS if c not in X.columns]
        if missing:
            raise ValueError(f"Input is missing features: {missing}")
        X = X[FEATURE_COLUMNS].copy()
        if "logistic" in self.model.__class__.__name__.lower():
            return self.scaler.transform(X)
        return X

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        X_prepared = self._prepare_features(X)
        return self.model.predict_proba(X_prepared)[:, 1]

    def predict(self, X: pd.DataFrame, threshold: float | None = None) -> np.ndarray:
        thr = self.threshold if threshold is None else threshold
        probs = self.predict_proba(X)
        return (probs >= thr).astype(int)


_ENGINE: FraudInference | None = None


def _get_engine() -> FraudInference:
    global _ENGINE
    if _ENGINE is None:
        _ENGINE = FraudInference()
    return _ENGINE


def predict_proba(X: pd.DataFrame) -> np.ndarray:
    engine = _get_engine()
    return engine.predict_proba(X)


def predict(X: pd.DataFrame, threshold: float) -> np.ndarray:
    engine = _get_engine()
    return engine.predict(X, threshold=threshold)


def main() -> None:
    df = load_data(str(DATA_PATH))
    sample = df[FEATURE_COLUMNS].sample(n=5, random_state=42)

    scores = predict_proba(sample)
    decisions = _get_engine().predict(sample)

    print("[infer] Example predictions")
    for idx, (score, decision) in enumerate(zip(scores, decisions), start=1):
        label = "high_risk" if decision == 1 else "low_risk"
        print(f"Row {idx}: risk_score={score:.6f} decision={label}")


if __name__ == "__main__":
    main()
