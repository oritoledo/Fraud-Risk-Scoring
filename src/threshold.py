from __future__ import annotations

import json

import joblib
import numpy as np
from sklearn.metrics import confusion_matrix, f1_score, precision_score, recall_score
from sklearn.model_selection import train_test_split

from src.config import DATA_PATH, FEATURE_COLUMNS, MODEL_PATH, SCALER_PATH, THRESHOLD_PATH
from src.data import load_data


def _metrics_at_threshold(y_true: np.ndarray, y_proba: np.ndarray, threshold: float) -> dict:
    preds = (y_proba >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, preds).ravel()
    precision = float(precision_score(y_true, preds, zero_division=0))
    recall = float(recall_score(y_true, preds, zero_division=0))
    f1 = float(f1_score(y_true, preds, zero_division=0))

    return {
        "threshold": round(float(threshold), 2),
        "precision": round(precision, 6),
        "recall": round(recall, 6),
        "f1": round(f1, 6),
        "tp": int(tp),
        "fp": int(fp),
        "fn": int(fn),
        "tn": int(tn),
        "confusion_matrix": [[int(tn), int(fp)], [int(fn), int(tp)]],
    }


def _predict_proba(model, scaler, X):
    model_name = model.__class__.__name__.lower()
    if "logistic" in model_name:
        X_input = scaler.transform(X)
    else:
        X_input = X
    return model.predict_proba(X_input)[:, 1]


def tune_thresholds(
    y_true: np.ndarray,
    y_proba: np.ndarray,
    target_recall: float = 0.90,
) -> dict:
    thresholds = np.round(np.arange(0.01, 1.00, 0.01), 2)
    rows = [_metrics_at_threshold(y_true, y_proba, float(th)) for th in thresholds]

    best_f1 = max(rows, key=lambda row: (row["f1"], row["precision"], -row["threshold"]))

    recall_candidates = [row for row in rows if row["recall"] >= target_recall]
    note = None
    if recall_candidates:
        recall_target_selected = max(
            recall_candidates,
            key=lambda row: (row["precision"], row["recall"]),
        )
    else:
        recall_target_selected = max(rows, key=lambda row: (row["recall"], row["precision"]))
        note = "No threshold met recall target; used max recall threshold"

    payload = {
        "recall_target": {
            "target_recall": target_recall,
            "threshold": recall_target_selected["threshold"],
            "precision": recall_target_selected["precision"],
            "recall": recall_target_selected["recall"],
            "f1": recall_target_selected["f1"],
            "confusion_matrix": recall_target_selected["confusion_matrix"],
        },
        "best_f1": {
            "threshold": best_f1["threshold"],
            "precision": best_f1["precision"],
            "recall": best_f1["recall"],
            "f1": best_f1["f1"],
            "confusion_matrix": best_f1["confusion_matrix"],
        },
    }
    if note is not None:
        payload["note"] = note

    return payload


def run_threshold() -> dict:
    df = load_data(str(DATA_PATH))
    X = df[FEATURE_COLUMNS]
    y = df["Class"]

    _, X_test, _, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=42,
        stratify=y,
    )

    model = joblib.load(MODEL_PATH)
    scaler = joblib.load(SCALER_PATH)

    y_proba = _predict_proba(model, scaler, X_test)
    payload = tune_thresholds(y_test.to_numpy(), y_proba, target_recall=0.90)

    with open(THRESHOLD_PATH, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)

    return payload


def main() -> None:
    payload = run_threshold()

    print("=" * 60)
    print("Threshold Tuning Report")
    print("=" * 60)
    print(f"Target recall: {payload['recall_target']['target_recall']:.2f}")
    print(
        "Best F1 threshold: "
        f"{payload['best_f1']['threshold']:.2f} "
        f"| precision={payload['best_f1']['precision']:.4f} "
        f"| recall={payload['best_f1']['recall']:.4f} "
        f"| f1={payload['best_f1']['f1']:.4f}"
    )
    print(
        "Recall-target threshold: "
        f"{payload['recall_target']['threshold']:.2f} "
        f"| precision={payload['recall_target']['precision']:.4f} "
        f"| recall={payload['recall_target']['recall']:.4f} "
        f"| f1={payload['recall_target']['f1']:.4f}"
    )
    if "note" in payload:
        print(f"Note: {payload['note']}")

    print(f"Saved threshold file to: {THRESHOLD_PATH}")


if __name__ == "__main__":
    main()
