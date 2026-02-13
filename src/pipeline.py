from __future__ import annotations

import argparse
from pathlib import Path

from src.evaluate import run_evaluate
from src.threshold import run_threshold
from src.train import run_train


ARTIFACT_PATHS = [
    "artifacts/model.pkl",
    "artifacts/scaler.pkl",
    "artifacts/metadata.json",
    "artifacts/roc_curve.png",
    "artifacts/pr_curve.png",
    "artifacts/threshold.json",
]


def _validate_artifacts(paths: list[str], label: str) -> None:
    missing_or_empty = []
    for p in paths:
        path = Path(p)
        if not path.exists() or path.stat().st_size == 0:
            missing_or_empty.append(p)
    if missing_or_empty:
        joined = ", ".join(missing_or_empty)
        raise RuntimeError(f"[{label}] Missing or empty artifact(s): {joined}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run end-to-end fraud scoring pipeline")
    parser.add_argument(
        "--skip-train",
        action="store_true",
        help="Skip training if artifacts/model.pkl already exists",
    )
    args = parser.parse_args()

    print("=" * 60)
    print("Fraud Risk Scoring Pipeline")
    print("=" * 60)

    train_out = {}
    if args.skip_train:
        model_path = Path("artifacts/model.pkl")
        if not model_path.exists() or model_path.stat().st_size == 0:
            raise RuntimeError(
                "--skip-train was set, but artifacts/model.pkl is missing or empty."
            )
        print("[pipeline] Skipping training step")
    else:
        print("[pipeline] Running train step")
        train_out = run_train()
        _validate_artifacts(
            ["artifacts/model.pkl", "artifacts/scaler.pkl", "artifacts/metadata.json"],
            "train",
        )

    print("[pipeline] Running evaluate step")
    eval_out = run_evaluate()
    _validate_artifacts(["artifacts/roc_curve.png", "artifacts/pr_curve.png"], "evaluate")

    print("[pipeline] Running threshold step")
    thr_out = run_threshold()
    _validate_artifacts(["artifacts/threshold.json"], "threshold")

    selected_model = train_out.get("selected_model", eval_out.get("model_name", "unknown"))
    recall_threshold = thr_out["recall_target"].get("threshold")
    if recall_threshold is None:
        recall_threshold = thr_out["best_f1"]["threshold"]

    print("\n" + "=" * 60)
    print("PIPELINE SUMMARY")
    print("=" * 60)
    print(f"Model: {selected_model}")
    print(f"Confusion Matrix: {eval_out['confusion_matrix']}")
    print(f"Precision: {eval_out['precision']:.4f}")
    print(f"Recall:    {eval_out['recall']:.4f}")
    print(f"F1:        {eval_out['f1']:.4f}")
    print(f"ROC-AUC:   {eval_out['roc_auc']:.4f}")
    print(f"PR-AUC:    {eval_out['pr_auc']:.4f}")
    print(f"Threshold(best_f1): {thr_out['best_f1']['threshold']}")
    print(f"Threshold(recall_target): {recall_threshold}")
    print("Artifacts:")
    for p in ARTIFACT_PATHS:
        pp = Path(p)
        if pp.exists():
            print(f"  - {pp} ({pp.stat().st_size} bytes)")
        else:
            print(f"  - MISSING: {pp}")


if __name__ == "__main__":
    main()
