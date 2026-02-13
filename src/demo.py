from __future__ import annotations

import json

import joblib
import pandas as pd
from sklearn.model_selection import train_test_split

from src.config import DATA_PATH, FEATURE_COLUMNS, MODEL_PATH, SCALER_PATH, THRESHOLD_PATH
from src.data import load_data


def _predict_scores(model, scaler, X: pd.DataFrame):
    if "logistic" in model.__class__.__name__.lower():
        X_input = scaler.transform(X)
    else:
        X_input = X
    return model.predict_proba(X_input)[:, 1]


def main() -> None:
    df = load_data(str(DATA_PATH))
    X = df[FEATURE_COLUMNS]
    y = df["Class"]

    _, X_test, _, _ = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=42,
        stratify=y,
    )

    sample = X_test.sample(n=5, random_state=42)

    model = joblib.load(MODEL_PATH)
    scaler = joblib.load(SCALER_PATH)

    with open(THRESHOLD_PATH, "r", encoding="utf-8") as f:
        thresholds = json.load(f)

    best_f1_threshold = float(thresholds["best_f1"]["threshold"])
    recall_target_threshold = thresholds["recall_target"].get("threshold")
    if recall_target_threshold is None:
        recall_target_threshold = best_f1_threshold
    else:
        recall_target_threshold = float(recall_target_threshold)

    scores = _predict_scores(model, scaler, sample)

    print("=" * 72)
    print("Demo Predictions (5 random test rows)")
    print("=" * 72)
    print(f"best_f1 threshold={best_f1_threshold:.2f}")
    print(f"recall_target threshold={recall_target_threshold:.2f}")

    for i, score in enumerate(scores, start=1):
        best_f1_decision = "high_risk" if score >= best_f1_threshold else "low_risk"
        recall_decision = "high_risk" if score >= recall_target_threshold else "low_risk"
        print(
            f"Row {i}: risk_score={float(score):.6f} | "
            f"best_f1={best_f1_decision} | recall_target={recall_decision}"
        )


if __name__ == "__main__":
    main()
