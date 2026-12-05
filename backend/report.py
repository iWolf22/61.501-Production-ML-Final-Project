"""Extra evaluation detail that train.py saves for the dashboard's training tab."""
import json
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np

RESULTS = Path(__file__).with_name("results")
BEIJING = ZoneInfo("Asia/Shanghai")
LEVELS = (("0-35", 0, 35), ("35-75", 35, 75), ("75-150", 75, 150), ("150+", 150, np.inf))
SPIKE = 15  # a rise of at least this much within the hour


def mean_errors(actual, columns, mask):
    return {name: float(np.abs(predicted[mask] - actual[mask]).mean()) for name, predicted in columns.items()}


def breakdown(times, actual, current, columns):
    """Held-out errors by month and by pollution level, and how well sharp rises are caught."""
    columns = {**columns, "persistence": current}
    months = np.array([datetime.fromtimestamp(t, BEIJING).strftime("%Y-%m") for t in times])
    real = actual - current >= SPIKE
    spikes = {}
    for name, predicted in columns.items():
        flagged = predicted - current >= SPIKE
        hits = int((real & flagged).sum())
        spikes[name] = {"recall": hits / max(int(real.sum()), 1),
                        "precision": hits / int(flagged.sum()) if flagged.any() else None}
    by_level = []
    for label, low, high in LEVELS:
        mask = (actual >= low) & (actual < high)
        if mask.any():
            by_level.append({"level": label, "hours": int(mask.sum()), "mae": mean_errors(actual, columns, mask)})
    return {
        "by_month": [{"month": month, "hours": int((months == month).sum()),
                      "mae": mean_errors(actual, columns, months == month)} for month in sorted(set(months))],
        "by_level": by_level, "spike_hours": int(real.sum()), "spikes": spikes,
    }


def research():
    """Cross-validated results saved by the notebooks and improve.py. Not recomputed by train.py."""
    reduction = json.loads((RESULTS / "reduction-results.json").read_text())["cross_validation"]
    found = json.loads((RESULTS / "improve-results.json").read_text())
    mae = {(row["method"], row["model"]): row["mae"] for row in reduction}
    models = (("LightGBM (tuned)", "lightgbm (tuned)"),
              ("Gradient boosting (tuned)", "hist_gradient_boosting (tuned)"),
              ("Random forest (tuned)", "random_forest (tuned)"), ("Linear regression", "linear_regression"))
    methods = (("All 35 inputs", "all 35"), ("Extra lags dropped (28)", "without lags"),
               ("Lasso, top 15", "lasso top 15"), ("Time inputs dropped (29)", "without clock"),
               ("One-hour changes dropped (29)", "without diffs"), ("Original 16", "original 16"),
               ("PCA, 99% of variance", "PCA 99%"), ("PCA, 95% of variance", "PCA 95%"),
               ("PCA, 90% of variance", "PCA 90%"))
    history = found["history"]["2024 onwards, complete rows"]
    return {
        "reduction": {
            "models": [label for label, _ in models],
            "rows": [{"method": label, "mae": [mae[key, model] for _, model in models]} for label, key in methods],
        },
        "steps": [
            {"step": "Gradient boosting, 28 inputs", "mae": found["features"]["current (28)"]["mae"]},
            {"step": "24 more inputs (52)", "mae": found["features"]["selected"]["mae"]},
            {"step": "Re-tuned", "mae": found["tune"]["best"]["mae"]},
            {"step": "Averaged with extra trees", "mae": history["average"]["mae"]},
        ],
    }
