from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
ARTIFACTS_DIR = BASE_DIR / "artifacts"

DATA_PATH = DATA_DIR / "creditcard.csv"
MODEL_PATH = ARTIFACTS_DIR / "model.pkl"
SCALER_PATH = ARTIFACTS_DIR / "scaler.pkl"
METADATA_PATH = ARTIFACTS_DIR / "metadata.json"
THRESHOLD_PATH = ARTIFACTS_DIR / "threshold.json"

ROC_PLOT_PATH = ARTIFACTS_DIR / "roc_curve.png"
PR_PLOT_PATH = ARTIFACTS_DIR / "pr_curve.png"

REQUIRED_COLUMNS = [
    "Time",
    *[f"V{i}" for i in range(1, 29)],
    "Amount",
    "Class",
]
FEATURE_COLUMNS = [col for col in REQUIRED_COLUMNS if col != "Class"]
