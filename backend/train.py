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
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from forecast_model import ChangeModel
from open_meteo import (
    AIR_MODEL, AIR_UNITS, AIR_URL, ARCHIVE_URL, FEATURES, HOUR, WEATHER_MODEL,
    WEATHER_UNITS, features, fetch, hourly, pm25,
)

ROOT = Path(__file__).resolve().parent
ARTIFACTS = ROOT / "artifacts"
EVALUATION = ROOT / "evaluation"
SNAPSHOT = EVALUATION / "archive.json.gz"
SEED = 21
DATES = {"start_date": "2024-01-01", "end_date": "2026-11-30"}
BEIJING = ZoneInfo("Asia/Shanghai")
START = int(datetime(2024, 1, 1, tzinfo=BEIJING).timestamp())
TEST_START = int(datetime(2025, 12, 1, tzinfo=BEIJING).timestamp())  # the final year is held out
END = int(datetime(2026, 12, 1, tzinfo=BEIJING).timestamp())
HOURS = list(range(START, END, HOUR))
GAP = 24 * HOUR  # hours dropped before the test year, so no training input overlaps it
# Chosen by cross-validation on the training period; see experiments.py and results/results.json.
GRADIENT_BOOSTING = {
    "max_iter": 1100, "learning_rate": 0.01808431561685683, "max_leaf_nodes": 114, "min_samples_leaf": 17,
    "l2_regularization": 5.1702579651546685, "max_features": 0.6269781456339298, "loss": "absolute_error",
}


def score(actual, predicted):
    mse = mean_squared_error(actual, predicted)
    return {"mae": float(mean_absolute_error(actual, predicted)), "rmse": float(mse**0.5), "mse": float(mse)}


def predict(model, inputs):
    return np.maximum(0, model.predict(inputs))


def examples(air, weather, start, end):
    rows = []
    for source in range(start, end - HOUR, HOUR):
        values = features(air, weather, source)
        target = pm25(air.get(source + HOUR))
        if values is not None and target is not None:
            rows.append((source + HOUR, values, target))
    # Open-Meteo has no weather for about 1,100 hours in late 2025, so some loss is expected.
    if len(rows) < 0.85 * ((end - start) // HOUR - 25):
        raise ValueError(f"Too few complete training examples in split starting at {start}")
    times, inputs, targets = zip(*rows)
    return np.asarray(times), np.asarray(inputs), np.asarray(targets)


def candidates():
    yield "gradient_boosting", GRADIENT_BOOSTING, ChangeModel(
        HistGradientBoostingRegressor(random_state=SEED, **GRADIENT_BOOSTING))
    yield "linear_regression", {}, ChangeModel(make_pipeline(StandardScaler(), LinearRegression()))


def fit(air, weather):
    _, train_x, train_y = examples(air, weather, START, TEST_START - GAP)
    test_times, test_x, test_y = examples(air, weather, TEST_START, END)
    models, test = {}, {}
    for name, parameters, model in candidates():
        models[name] = model.fit(train_x, train_y)
        test[name] = {"parameters": parameters, **score(test_y, predict(model, test_x))}
    report = {
        "seed": SEED,
        "target": "one-hour change in PM2.5, added to the current value",
        "split_rows": {"train": len(train_y), "test": len(test_y)},
        "split_boundaries_utc": [datetime.fromtimestamp(t, UTC).isoformat()
                                 for t in (START, TEST_START - GAP, TEST_START, END)],
        "persistence": {"test": score(test_y, test_x[:, 0])},
        "test": test,
    }
    columns = {name: predict(model, test_x) for name, model in models.items()}
    np.savetxt(EVALUATION / "held-out.csv",
               np.column_stack((test_times, test_y, test_x[:, 0], *columns.values())),
               delimiter=",", header=",".join(("target_epoch", "cams_pm25", "persistence", *columns)),
               comments="", fmt=("%d", "%.8f", "%.8f", "%.8f", "%.8f"))
    return models, report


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
    joblib.dump(models, ARTIFACTS / "model.joblib", compress=3)
    model_digest = hashlib.sha256((ARTIFACTS / "model.joblib").read_bytes()).hexdigest()
    report.update(
        model_id=f"{os.getenv('GITHUB_SHA', 'local')[:12]}-{model_digest[:12]}",
        model_sha256=model_digest, features=FEATURES, weather_model=WEATHER_MODEL, air_model=AIR_MODEL,
        archive_sha256=digest, data_coverage={
            "expected_hours": len(HOURS),
            "air_hours": sum(t in air for t in HOURS),
            "weather_hours": sum(t in weather for t in HOURS),
            "complete_hours": sum(all(v is not None and np.isfinite(v) for v in (*air[t], *weather[t]))
                                  for t in HOURS if t in air and t in weather),
        },
    )
    SNAPSHOT.write_bytes(gzip.compress(raw, mtime=0))
    (ARTIFACTS / "metrics.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({key: report[key] for key in ("model_id", "data_coverage", "test", "persistence")}, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train and evaluate the Beijing PM2.5 model.")
    parser.add_argument("--snapshot", type=Path, help="Reproduce training from an archived archive.json.gz.")
    train(parser.parse_args().snapshot)
