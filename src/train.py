from __future__ import annotations

import json
from datetime import datetime, timezone

import joblib
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from src.config import (
    ARTIFACTS_DIR,
    DATA_PATH,
    FEATURE_COLUMNS,
    METADATA_PATH,
    MODEL_PATH,
    SCALER_PATH,
)
from src.data import load_data


def train_models(df: pd.DataFrame) -> dict:
    X = df[FEATURE_COLUMNS]
    y = df["Class"]

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=42,
        stratify=y,
    )

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    candidates = {
        "logistic_regression": LogisticRegression(
            class_weight="balanced",
            max_iter=1000,
            random_state=42,
        ),
        "random_forest": RandomForestClassifier(
            n_estimators=300,
            class_weight="balanced",
            random_state=42,
            n_jobs=-1,
        ),
    }

    results = {}
    fitted_models = {}

    for name, model in candidates.items():
        if name == "logistic_regression":
            model.fit(X_train_scaled, y_train)
            probs = model.predict_proba(X_test_scaled)[:, 1]
        else:
            model.fit(X_train, y_train)
            probs = model.predict_proba(X_test)[:, 1]

        pr_auc = average_precision_score(y_test, probs)
        results[name] = {"pr_auc": float(pr_auc)}
        fitted_models[name] = model

    best_name = max(results, key=lambda k: results[k]["pr_auc"])
    best_model = fitted_models[best_name]

    return {
        "best_name": best_name,
        "best_model": best_model,
        "scaler": scaler,
        "results": results,
        "feature_columns": FEATURE_COLUMNS,
    }


def run_train() -> dict:
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)

    df = load_data(str(DATA_PATH))
    training_output = train_models(df)

    joblib.dump(training_output["best_model"], MODEL_PATH)
    joblib.dump(training_output["scaler"], SCALER_PATH)

    metadata = {
        "model_name": training_output["best_name"],
        "selection_metric": "pr_auc",
        "model_scores": training_output["results"],
        "feature_columns": training_output["feature_columns"],
        "train_timestamp_utc": datetime.now(timezone.utc).isoformat(),
    }

    with open(METADATA_PATH, "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)

    return {
        "selected_model": metadata["model_name"],
        "selection_metric": metadata["selection_metric"],
        "model_scores": metadata["model_scores"],
        "train_timestamp_utc": metadata["train_timestamp_utc"],
        "paths": {
            "model": str(MODEL_PATH),
            "scaler": str(SCALER_PATH),
            "metadata": str(METADATA_PATH),
        },
    }


def main() -> None:
    result = run_train()
    print("[train] Model training complete")
    print(f"[train] Selected model: {result['selected_model']}")
    print(f"[train] Saved model to: {MODEL_PATH}")
    print(f"[train] Saved scaler to: {SCALER_PATH}")
    print(f"[train] Saved metadata to: {METADATA_PATH}")


if __name__ == "__main__":
    main()
