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
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from open_meteo import (
    AIR_MODEL, AIR_UNITS, AIR_URL, ARCHIVE_URL, FEATURES, HOUR, WEATHER_MODEL,
    WEATHER_UNITS, features, fetch, hourly, pm25,
)

ROOT = Path(__file__).resolve().parent
ARTIFACTS = ROOT / "artifacts"
EVALUATION = ROOT / "evaluation"
SNAPSHOT = EVALUATION / "archive.json.gz"
SEED = 21
DATES = {"start_date": "2024-01-01", "end_date": "2024-12-31"}
BEIJING = ZoneInfo("Asia/Shanghai")
START = int(datetime(2024, 1, 1, tzinfo=BEIJING).timestamp())
END = int(datetime(2025, 1, 1, tzinfo=BEIJING).timestamp())
HOURS = list(range(START, END, HOUR))
TRAIN_END = HOURS[int(len(HOURS) * 0.70)]
VALIDATION_END = HOURS[int(len(HOURS) * 0.85)]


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
    if len(rows) < 0.9 * ((end - start) // HOUR - 25):
        raise ValueError(f"Too few complete training examples in split starting at {start}")
    times, inputs, targets = zip(*rows)
    return np.asarray(times), np.asarray(inputs), np.asarray(targets)


def candidates():
    yield "linear_regression", {}, make_pipeline(StandardScaler(), LinearRegression())
    for depth in (4, 8, 12):
        yield "random_forest", {"max_depth": depth, "n_estimators": 80}, RandomForestRegressor(
            n_estimators=80, max_depth=depth, random_state=SEED, n_jobs=1,
        )


def fit(air, weather):
    _, train_x, train_y = examples(air, weather, START, TRAIN_END)
    _, validation_x, validation_y = examples(air, weather, TRAIN_END, VALIDATION_END)
    test_times, test_x, test_y = examples(air, weather, VALIDATION_END, END)
    trials = []
    best = {}
    for name, parameters, model in candidates():
        model.fit(train_x, train_y)
        metrics = score(validation_y, predict(model, validation_x))
        trials.append({"model": name, "parameters": parameters, "validation": metrics})
        if name not in best or metrics["mae"] < best[name][0]:
            best[name] = (metrics["mae"], parameters, model)
    report = {
        "seed": SEED,
        "split_rows": {"train": len(train_y), "validation": len(validation_y), "test": len(test_y)},
        "split_boundaries_utc": [datetime.fromtimestamp(t, UTC).isoformat()
                                 for t in (START, TRAIN_END, VALIDATION_END, END)],
        "persistence": {"validation": score(validation_y, validation_x[:, 0]),
                        "test": score(test_y, test_x[:, 0])},
        "trials": trials,
        "test": {name: {"parameters": params, **score(test_y, predict(model, test_x))}
                 for name, (_, params, model) in best.items()},
    }
    models = {name: model for name, (_, _, model) in best.items()}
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
            "air": fetch(AIR_URL, AIR_UNITS, domains=AIR_MODEL, read_timeout=60, **DATES),
            "weather": fetch(ARCHIVE_URL, WEATHER_UNITS, models=WEATHER_MODEL, read_timeout=60, **DATES),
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
