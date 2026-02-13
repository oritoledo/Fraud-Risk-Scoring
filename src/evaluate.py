from __future__ import annotations

import json

import joblib
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    roc_auc_score,
    roc_curve,
    recall_score,
)
from sklearn.model_selection import train_test_split

from src.config import (
    DATA_PATH,
    FEATURE_COLUMNS,
    METADATA_PATH,
    MODEL_PATH,
    PR_PLOT_PATH,
    ROC_PLOT_PATH,
    SCALER_PATH,
)
from src.data import load_data


def _load_model_stack():
    model = joblib.load(MODEL_PATH)
    scaler = joblib.load(SCALER_PATH)
    metadata = {}
    if METADATA_PATH.exists():
        with open(METADATA_PATH, "r", encoding="utf-8") as f:
            metadata = json.load(f)
    return model, scaler, metadata


def _get_probabilities(model, scaler, X_test: np.ndarray):
    model_name = model.__class__.__name__.lower()
    if "logistic" in model_name:
        X_input = scaler.transform(X_test)
    else:
        X_input = X_test
    return model.predict_proba(X_input)[:, 1]


def run_evaluate() -> dict:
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

    model, scaler, metadata = _load_model_stack()
    y_proba = _get_probabilities(model, scaler, X_test)
    y_pred = (y_proba >= 0.5).astype(int)

    cm = confusion_matrix(y_test, y_pred)
    precision = precision_score(y_test, y_pred, zero_division=0)
    recall = recall_score(y_test, y_pred, zero_division=0)
    f1 = f1_score(y_test, y_pred, zero_division=0)
    roc_auc = roc_auc_score(y_test, y_proba)
    pr_auc = average_precision_score(y_test, y_proba)

    fpr, tpr, _ = roc_curve(y_test, y_proba)
    pr, rc, _ = precision_recall_curve(y_test, y_proba)

    plt.figure(figsize=(6, 4))
    plt.plot(fpr, tpr, label=f"ROC-AUC={roc_auc:.4f}")
    plt.plot([0, 1], [0, 1], linestyle="--")
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title("ROC Curve")
    plt.legend(loc="lower right")
    plt.tight_layout()
    plt.savefig(ROC_PLOT_PATH)
    plt.close()

    plt.figure(figsize=(6, 4))
    plt.plot(rc, pr, label=f"PR-AUC={pr_auc:.4f}")
    plt.xlabel("Recall")
    plt.ylabel("Precision")
    plt.title("Precision-Recall Curve")
    plt.legend(loc="lower left")
    plt.tight_layout()
    plt.savefig(PR_PLOT_PATH)
    plt.close()

    return {
        "model_name": metadata.get("model_name", "unknown") if metadata else "unknown",
        "confusion_matrix": cm.tolist(),
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
        "roc_auc": float(roc_auc),
        "pr_auc": float(pr_auc),
        "paths": {
            "roc_curve": str(ROC_PLOT_PATH),
            "pr_curve": str(PR_PLOT_PATH),
        },
    }


def main() -> None:
    result = run_evaluate()
    print("=" * 60)
    print("Evaluation Report")
    print("=" * 60)
    print(f"Model: {result['model_name']}")
    print(f"Confusion Matrix:\n{np.array(result['confusion_matrix'])}")
    print(f"Precision: {result['precision']:.4f}")
    print(f"Recall:    {result['recall']:.4f}")
    print(f"F1 Score:  {result['f1']:.4f}")
    print(f"ROC-AUC:   {result['roc_auc']:.4f}")
    print(f"PR-AUC:    {result['pr_auc']:.4f}")
    print(f"Saved ROC curve to: {ROC_PLOT_PATH}")
    print(f"Saved PR curve to:  {PR_PLOT_PATH}")


if __name__ == "__main__":
    main()
