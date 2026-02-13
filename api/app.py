from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Literal

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException, Query
from pydantic import BaseModel

from src.config import (
    FEATURE_COLUMNS,
    METADATA_PATH,
    MODEL_PATH,
    SCALER_PATH,
    THRESHOLD_PATH,
)

app = FastAPI(title="Fraud Risk Scoring API", version="1.0.0")


class PredictRequest(BaseModel):
    record: Dict[str, Any]


class PredictBatchRequest(BaseModel):
    records: List[Dict[str, Any]]


def _require_file(path: Path) -> None:
    if not path.exists() or path.stat().st_size == 0:
        raise RuntimeError(
            f"Missing required artifact: {path}. Run `python -m src.pipeline` first."
        )


def _normalize_record(record: Dict[str, Any]) -> Dict[str, float]:
    normalized: Dict[str, float] = {}
    for feature in FEATURE_COLUMNS:
        value = record.get(feature, 0.0)
        try:
            normalized[feature] = float(value)
        except (TypeError, ValueError):
            raise HTTPException(
                status_code=422,
                detail=(
                    f"Invalid value for feature '{feature}': {value!r}. "
                    "All feature values must be numeric."
                ),
            )
    return normalized


def _records_to_dataframe(records: List[Dict[str, Any]]) -> pd.DataFrame:
    normalized = [_normalize_record(record) for record in records]
    return pd.DataFrame(normalized, columns=FEATURE_COLUMNS)


def _predict_scores(df: pd.DataFrame):
    model = app.state.model
    scaler = app.state.scaler

    if "logistic" in model.__class__.__name__.lower():
        X = scaler.transform(df)
    else:
        X = df

    return model.predict_proba(X)[:, 1]


def _threshold_for_mode(mode: str) -> float:
    if mode == "best_f1":
        return float(app.state.thresholds["best_f1"]["threshold"])
    return float(app.state.thresholds["recall_target"]["threshold"])


def _predict_result(record: Dict[str, Any], mode: str) -> Dict[str, Any]:
    df = _records_to_dataframe([record])
    score = float(_predict_scores(df)[0])
    threshold = _threshold_for_mode(mode)

    return {
        "risk_score": score,
        "decision": "high_risk" if score >= threshold else "low_risk",
        "threshold_used": threshold,
        "model": app.state.metadata.get("model_name", "unknown"),
    }


@app.on_event("startup")
def load_artifacts() -> None:
    _require_file(MODEL_PATH)
    _require_file(SCALER_PATH)
    _require_file(METADATA_PATH)
    _require_file(THRESHOLD_PATH)

    app.state.model = joblib.load(MODEL_PATH)
    app.state.scaler = joblib.load(SCALER_PATH)

    with open(METADATA_PATH, "r", encoding="utf-8") as f:
        app.state.metadata = json.load(f)

    with open(THRESHOLD_PATH, "r", encoding="utf-8") as f:
        threshold_payload = json.load(f)

    recall_threshold = threshold_payload.get("recall_target", {}).get("threshold")
    if recall_threshold is None:
        recall_threshold = threshold_payload["best_f1"]["threshold"]

    app.state.thresholds = {
        "best_f1": {
            "threshold": float(threshold_payload["best_f1"]["threshold"]),
        },
        "recall_target": {
            "threshold": float(recall_threshold),
        },
    }


@app.get("/health")
def health() -> dict:
    return {"status": "ok"}


@app.post("/predict")
def predict(
    request: PredictRequest,
    mode: Literal["best_f1", "recall_target"] = Query(default="recall_target"),
) -> dict:
    return _predict_result(request.record, mode)


@app.post("/predict_batch")
def predict_batch(
    request: PredictBatchRequest,
    mode: Literal["best_f1", "recall_target"] = Query(default="recall_target"),
) -> dict:
    return {
        "results": [_predict_result(record, mode) for record in request.records]
    }
