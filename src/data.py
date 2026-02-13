from __future__ import annotations

from pathlib import Path

import pandas as pd

from src.config import REQUIRED_COLUMNS


def _validate_schema(df: pd.DataFrame) -> None:
    missing = [col for col in REQUIRED_COLUMNS if col not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing}")


def _validate_target(df: pd.DataFrame) -> None:
    classes = set(df["Class"].dropna().unique().tolist())
    if not classes.issubset({0, 1}):
        raise ValueError(f"`Class` must be binary 0/1. Found: {sorted(classes)}")


def load_data(path: str) -> pd.DataFrame:
    csv_path = Path(path)
    if not csv_path.exists():
        raise FileNotFoundError(f"Data file not found: {csv_path}")

    df = pd.read_csv(csv_path)
    _validate_schema(df)
    _validate_target(df)

    missing_count = int(df.isna().sum().sum())
    if missing_count > 0:
        df = df.dropna().reset_index(drop=True)
        print(
            f"[data] Dropped {missing_count} missing values across dataset. "
            f"New shape: {df.shape}"
        )

    return df
