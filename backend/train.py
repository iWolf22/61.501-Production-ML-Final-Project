import argparse
import gzip
import hashlib
import json
import os
from datetime import UTC, datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import joblib
import numpy as np
from lightgbm import LGBMRegressor
from sklearn.ensemble import ExtraTreesRegressor, HistGradientBoostingRegressor, RandomForestRegressor, VotingRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from forecasting import CHANGE_MODELS, MODELS, OPTIONAL_MODELS, model_inputs, predict
from open_meteo import (
    AIR_MODEL, AIR_UNITS, AIR_URL, ARCHIVE_URL, CHANGE_FEATURES, HOUR, WEATHER_MODEL,
    WEATHER_UNITS, change_features, fetch, hourly, pm25,
)
from report import breakdown, research

ROOT = Path(__file__).resolve().parent
ARTIFACTS = ROOT / "artifacts"
EVALUATION = ROOT / "evaluation"
SNAPSHOT = EVALUATION / "archive.json.gz"
SEED = 21
DATES = {"start_date": "2024-01-01", "end_date": "2026-11-30"}
BEIJING = ZoneInfo("Asia/Shanghai")


def epoch(year, month, day=1):
    return int(datetime(year, month, day, tzinfo=BEIJING).timestamp())


# Train, then choose on validation, then refit on both and score the held-out year.
START, TRAIN_END, VALIDATION_END, END = epoch(2024, 1), epoch(2025, 9), epoch(2025, 12), epoch(2026, 12)
HOURS = list(range(START, END, HOUR))
GAP = 24 * HOUR  # hours dropped between the refit rows and the held-out year
# The boosted ensemble averages these two. Settings and inputs come from cross-validation in improve.py.
BOOSTING = {
    "max_iter": 1300, "learning_rate": 0.0238384558247644, "max_leaf_nodes": 112, "min_samples_leaf": 25,
    "l2_regularization": 1.386619773542822, "max_features": 0.6400552316797415, "loss": "absolute_error",
}
# Tuned in experiments.py (results/results.json).
TUNED = {name: entry["best"]["parameters"] for name, entry in
         json.loads((Path(__file__).resolve().parent / "results" / "results.json").read_text())["tune"].items()}
TREES = {"n_estimators": 100, "min_samples_leaf": 3, "max_features": 0.8}


def score(actual, predicted):
    mse = mean_squared_error(actual, predicted)
    return {"mae": float(mean_absolute_error(actual, predicted)), "rmse": float(mse**0.5), "mse": float(mse)}


def examples(air, weather, start, end):
    rows = []
    for source in range(start, end - HOUR, HOUR):
        values = change_features(air, weather, source)
        target = pm25(air.get(source + HOUR))
        if values is not None and target is not None:
            rows.append((source + HOUR, values, target))
    # The weather archive has long gaps in late 2025 (about 45% of September to November is unusable).
    if len(rows) < 0.5 * ((end - start) // HOUR - 25):
        raise ValueError(f"Too few complete training examples in split starting at {start}")
    times, inputs, targets = zip(*rows)
    return np.asarray(times), np.asarray(inputs), np.asarray(targets)


def candidates():
    yield "linear_regression", {}, make_pipeline(StandardScaler(), LinearRegression())
    for depth in (4, 8, 12):
        yield "random_forest", {"max_depth": depth, "n_estimators": 80}, RandomForestRegressor(
            n_estimators=80, max_depth=depth, random_state=SEED, n_jobs=1,
        )
    yield "gradient_boosting", TUNED["hist_gradient_boosting"], HistGradientBoostingRegressor(
        **TUNED["hist_gradient_boosting"], early_stopping=False, random_state=SEED,
    )
    # 100 trees instead of the tuned 400: 0.3% higher cross-validated error for a model a quarter of the size.
    forest = {**TUNED["random_forest"], "n_estimators": 100}
    yield "tuned_random_forest", forest, RandomForestRegressor(**forest, random_state=SEED, n_jobs=-1)
    yield "lightgbm", TUNED["lightgbm"], LGBMRegressor(**TUNED["lightgbm"], random_state=SEED, verbose=-1)
    yield "boosted_ensemble", {"gradient_boosting": BOOSTING, "extra_trees": TREES}, VotingRegressor([
        ("gradient_boosting", HistGradientBoostingRegressor(**BOOSTING, early_stopping=False, random_state=SEED)),
        ("extra_trees", ExtraTreesRegressor(**TREES, random_state=SEED, n_jobs=1)),
    ])


def train_model(name, model, inputs, targets):
    return model.fit(model_inputs(name, inputs), targets - inputs[:, 0] if name in CHANGE_MODELS else targets)


def fit(air, weather):
    _, train_x, train_y = examples(air, weather, START, TRAIN_END)
    _, validation_x, validation_y = examples(air, weather, TRAIN_END, VALIDATION_END)
    _, refit_x, refit_y = examples(air, weather, START, VALIDATION_END - GAP)
    test_times, test_x, test_y = examples(air, weather, VALIDATION_END, END)
    trials = []
    best = {}
    for name, parameters, model in candidates():
        train_model(name, model, train_x, train_y)
        metrics = score(validation_y, predict(name, model, validation_x))
        trials.append({"model": name, "parameters": parameters, "validation": metrics})
        if name not in best or metrics["mae"] < best[name][0]:
            best[name] = (metrics["mae"], parameters, model)
    models = {name: train_model(name, best[name][2], refit_x, refit_y) for name in MODELS}
    models["tuned_random_forest"].n_jobs = 1  # one thread when serving
    columns = {name: predict(name, model, test_x) for name, model in models.items()}
    report = {
        "seed": SEED,
        "split_rows": {"train": len(train_y), "validation": len(validation_y), "refit": len(refit_y),
                       "test": len(test_y)},
        "split_boundaries_utc": [datetime.fromtimestamp(t, UTC).isoformat()
                                 for t in (START, TRAIN_END, VALIDATION_END, END)],
        "persistence": {"validation": score(validation_y, validation_x[:, 0]),
                        "test": score(test_y, test_x[:, 0])},
        "trials": trials,
        "test": {name: {"parameters": best[name][1], **score(test_y, columns[name])} for name in models},
    }
    report["evaluation"] = breakdown(test_times, test_y, test_x[:, 0], columns)
    report["research"] = research()
    np.savetxt(EVALUATION / "held-out.csv",
               np.column_stack((test_times, test_y, test_x[:, 0], *columns.values())),
               delimiter=",", header=",".join(("target_epoch", "cams_pm25", "persistence", *columns)),
               comments="", fmt=("%d", *("%.8f",) * (2 + len(columns))))
    return models, report


def complete(row):
    """True when an hour has a row and none of its readings is missing."""
    return row is not None and all(v is not None and np.isfinite(v) for v in row)


def train(snapshot):
    ARTIFACTS.mkdir(exist_ok=True)
    EVALUATION.mkdir(exist_ok=True)
    if snapshot:
        raw = gzip.decompress(snapshot.read_bytes())
    else:
        raw = json.dumps({
            "air": fetch(AIR_URL, AIR_UNITS, domains=AIR_MODEL, read_timeout=180, **DATES),
            "weather": fetch(ARCHIVE_URL, WEATHER_UNITS, models=WEATHER_MODEL, read_timeout=180, **DATES),
        }, sort_keys=True).encode()
    payload = json.loads(raw)
    air = hourly(payload["air"], AIR_UNITS)
    weather = hourly(payload["weather"], WEATHER_UNITS)
    models, report = fit(air, weather)
    digest = hashlib.sha256(raw).hexdigest()
    joblib.dump({n: m for n, m in models.items() if n not in OPTIONAL_MODELS}, ARTIFACTS / "model.joblib", compress=3)
    model_digest = hashlib.sha256((ARTIFACTS / "model.joblib").read_bytes()).hexdigest()
    optional = {}
    for name in OPTIONAL_MODELS:
        joblib.dump(models[name], ARTIFACTS / f"{name}.joblib", compress=3)
        optional[name] = hashlib.sha256((ARTIFACTS / f"{name}.joblib").read_bytes()).hexdigest()
    report.update(
        model_id=f"{os.getenv('GITHUB_SHA', 'local')[:12]}-{model_digest[:12]}",
        model_sha256=model_digest, optional_sha256=optional, features=CHANGE_FEATURES, weather_model=WEATHER_MODEL, air_model=AIR_MODEL,
        archive_sha256=digest, data_coverage={
            "expected_hours": len(HOURS),
            "air_hours": sum(complete(air.get(t)) for t in HOURS),
            "weather_hours": sum(complete(weather.get(t)) for t in HOURS),
            "complete_hours": sum(complete(air.get(t)) and complete(weather.get(t)) for t in HOURS),
        },
    )
    SNAPSHOT.write_bytes(gzip.compress(raw, mtime=0))
    (ARTIFACTS / "metrics.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({key: report[key] for key in ("model_id", "data_coverage", "test", "persistence")}, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train and evaluate the Beijing PM2.5 model.")
    parser.add_argument("--snapshot", type=Path, help="Reproduce training from an archived archive.json.gz.")
    train(parser.parse_args().snapshot)
