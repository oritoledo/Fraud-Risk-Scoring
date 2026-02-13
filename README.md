# fraud-risk-scoring

## What It Is

This project is an imbalanced fraud detection system for credit card transactions.
A RandomForest model is selected from model comparison and evaluated with class-imbalance-aware metrics.
Threshold tuning is applied to produce two operating points: `best_f1` and `recall_target`.
Predictions are served through a FastAPI service for single and batch scoring.

## Results

- Confusion matrix: `[[56861, 3], [23, 75]]`
- Precision `0.9615`, Recall `0.7653`, F1 `0.8523`
- ROC-AUC `0.9567`, PR-AUC `0.8610`
- PR-AUC is especially important in imbalanced fraud detection because accuracy can be misleading.

## How To Run

```bash
source .venv/bin/activate
python -m src.pipeline
```

Start API:

```bash
python -m uvicorn api.app:app --reload
```

Open docs:

```text
http://127.0.0.1:8000/docs
```

## Thresholding

- `0.5` is not a sacred threshold; threshold is a business operating point, not a model quality metric.
- `best_f1` balances precision and recall; `recall_target` prioritizes catching fraud while controlling precision.
- Fraud decisions are cost-sensitive: false negatives miss fraud, false positives create review friction and cost.

## Production Considerations

- Monitor data drift and recalibrate thresholds as fraud patterns change.
- Track precision, recall, and PR-AUC over time, not only aggregate accuracy.
- Alert on sudden false-positive spikes or recall drops.
