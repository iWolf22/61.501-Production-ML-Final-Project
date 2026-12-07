"""Extra evaluation detail that train.py saves for the dashboard's training tab."""
import json
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np

from open_meteo import AIR_UNITS, CHANGE_FEATURES, FEATURES, WEATHER_UNITS

RESULTS = Path(__file__).with_name("results")
BEIJING = ZoneInfo("Asia/Shanghai")
LEVELS = (("0-35", 0, 35), ("35-75", 35, 75), ("75-150", 75, 150), ("150+", 150, np.inf))
SPIKE = 15  # a rise of at least this much within the hour
HIGH = 75  # PM2.5 at or above this counts as a high-pollution hour
RECALLS = tuple(step / 20 for step in range(1, 20))  # where the precision-recall curves are read


def detection(real, flagged):
    """Precision, recall and F1 for a yes-or-no event."""
    hits = int((real & flagged).sum())
    total = int(real.sum() + flagged.sum())
    return {"recall": hits / max(int(real.sum()), 1),
            "precision": hits / int(flagged.sum()) if flagged.any() else None,
            "f1": 2 * hits / total if total else None}


def mean_errors(actual, columns, mask):
    return {name: float(np.abs(predicted[mask] - actual[mask]).mean()) for name, predicted in columns.items()}


def mean_bias(actual, columns, mask):
    """Mean of forecast minus actual. Negative means the model forecasts too low."""
    return {name: float((predicted[mask] - actual[mask]).mean()) for name, predicted in columns.items()}


def precision_at_recall(real, scores):
    """Precision at the first alert threshold that catches each share in RECALLS of the real events."""
    order = np.argsort(-scores, kind="stable")
    ranked, hits = scores[order], np.cumsum(real[order])
    # A threshold cannot separate tied scores, so only the last row of each tie is a usable cut.
    cut = np.append(ranked[:-1] != ranked[1:], True)
    recall = hits[cut] / max(hits[-1], 1)
    precision = hits[cut] / (np.flatnonzero(cut) + 1)
    return [float(precision[min(np.searchsorted(recall, level), len(recall) - 1)]) for level in RECALLS]


def feature_groups():
    """The ensemble's inputs by kind, as column positions in CHANGE_FEATURES."""
    groups = {
        "Pollutant changes": [name for name in CHANGE_FEATURES if "_diff_" in name],
        "Current pollutants": list(AIR_UNITS),
        "PM2.5 history and ratios": [*FEATURES[len(AIR_UNITS) + len(WEATHER_UNITS):],
                                     "pm25_share_of_pm10", "pm25_minus_mean_24h"],
        "Time of day, week and year": [name for name in CHANGE_FEATURES if name.startswith(("hour_", "dow_", "doy_"))],
        "Current weather": [*WEATHER_UNITS, "humidity_gap"],
        "Next-hour weather forecast": [name for name in CHANGE_FEATURES if name.endswith("_next")],
    }
    return {label: [CHANGE_FEATURES.index(name) for name in names] for label, names in groups.items()}


def importance(model, inputs, actual, seed, repeats=3):
    """Rise in the ensemble's held-out MAE when one group of inputs is shuffled between hours."""
    current = inputs[:, 0].copy()  # the forecast is current PM2.5 plus the predicted change

    def error(rows):
        return float(np.abs(np.maximum(0, current + model.predict(rows)) - actual).mean())

    base = error(inputs)
    random = np.random.default_rng(seed)
    result = []
    for label, positions in feature_groups().items():
        errors = []
        for _ in range(repeats):
            shuffled = inputs.copy()
            shuffled[:, positions] = inputs[random.permutation(len(inputs))][:, positions]
            errors.append(error(shuffled))
        result.append({"group": label, "inputs": len(positions), "mae_increase": float(np.mean(errors)) - base})
    return sorted(result, key=lambda row: -row["mae_increase"])


def breakdown(times, actual, current, columns):
    """Held-out errors by month and by pollution level, and how well sharp rises are caught."""
    columns = {**columns, "persistence": current}
    months = np.array([datetime.fromtimestamp(t, BEIJING).strftime("%Y-%m") for t in times])
    real = actual - current >= SPIKE
    spikes = {name: detection(real, predicted - current >= SPIKE) for name, predicted in columns.items()}
    high_pollution = {name: detection(actual >= HIGH, predicted >= HIGH) for name, predicted in columns.items()}
    by_level = []
    for label, low, high in LEVELS:
        mask = (actual >= low) & (actual < high)
        if mask.any():
            by_level.append({"level": label, "hours": int(mask.sum()), "mae": mean_errors(actual, columns, mask),
                             "bias": mean_bias(actual, columns, mask)})
    hours = np.array([datetime.fromtimestamp(t, BEIJING).hour for t in times])
    by_hour = [{"hour": int(hour), "hours": int((hours == hour).sum()), "mae": mean_errors(actual, columns, hours == hour),
                "bias": mean_bias(actual, columns, hours == hour)} for hour in sorted(set(hours))]
    curves = {
        "recall": list(RECALLS),
        # "No change" never forecasts a rise, so it has no curve for sharp rises.
        "rises": {name: precision_at_recall(real, predicted - current) for name, predicted in columns.items()
                  if name != "persistence"},
        "high": {name: precision_at_recall(actual >= HIGH, predicted) for name, predicted in columns.items()},
    }
    return {
        "by_month": [{"month": month, "hours": int((months == month).sum()),
                      "mae": mean_errors(actual, columns, months == month)} for month in sorted(set(months))],
        "by_level": by_level, "by_hour": by_hour, "curves": curves, "spike_hours": int(real.sum()), "spikes": spikes,
        "high_hours": int((actual >= HIGH).sum()), "high": high_pollution,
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
    fewer = (("All 52 inputs", "all 52"), ("Correlated inputs dropped", "correlation < 0.95"),
             ("Current weather dropped", "without current weather"), ("Top 30 by boosting gain", "boosting gain, top 30"),
             ("Top 20 by lasso", "lasso, top 20"), ("One-hour changes dropped", "without one-hour changes"))
    mixes = (("Gradient boosting alone", "gradient boosting"),
             ("Boosted ensemble (deployed)", "current ensemble (gradient boosting + extra trees)"),
             ("Equal mix: linear, random forest, boosting", "average: the three dashboard types"),
             ("Weighted mix of those three", "weighted: the three dashboard types"),
             ("Stacked mix of those three", "stacking: the three dashboard types"),
             ("Weighted mix with extra trees", "weighted: those plus extra trees"))
    return {
        "fewer": [{"method": label, "inputs": round(found["reduce"][key]["inputs"]),
                   "boosting": found["reduce"][key]["gradient boosting"]["mae"],
                   "ensemble": found["reduce"][key]["ensemble"]["mae"]} for label, key in fewer],
        "mixes": [{"method": label, "mae": found["blend"][key]["mae"],
                   "weights": found["blend"][key].get("weights")} for label, key in mixes],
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
