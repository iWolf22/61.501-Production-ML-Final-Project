import hashlib
import json
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime
from functools import lru_cache
from pathlib import Path

import joblib
import requests
from flask import Flask, request

from forecasting import CHANGE_MODELS, MODELS, OPTIONAL_MODELS, predict
from open_meteo import (
    AIR_MODEL, CHANGE_FEATURES, HOUR, WEATHER_MODEL, change_features, features, hour_start, pm25,
    recent_air, recent_weather,
)

ARTIFACTS = Path(__file__).with_name("artifacts")
REPLAY_HOURS = 24
app = Flask(__name__, static_folder=None)
app.config["MAX_CONTENT_LENGTH"] = 8_192


@lru_cache(maxsize=1)
def artifact():
    report = json.loads((ARTIFACTS / "metrics.json").read_text())
    model_path = ARTIFACTS / "model.joblib"
    if (report["features"], report["air_model"], report["weather_model"]) != (CHANGE_FEATURES, AIR_MODEL, WEATHER_MODEL):
        raise ValueError("The model artifact uses a different input contract")
    if hashlib.sha256(model_path.read_bytes()).hexdigest() != report["model_sha256"]:
        raise ValueError("Model and metrics are from different training runs")
    models = joblib.load(model_path)
    if set(models) != set(MODELS) - set(OPTIONAL_MODELS):
        raise ValueError("The model artifact contains an unexpected set of models")
    for name in OPTIONAL_MODELS:
        # A missing library must not take the other models down; this one then shows as unavailable.
        try:
            path = ARTIFACTS / f"{name}.joblib"
            if hashlib.sha256(path.read_bytes()).hexdigest() != report["optional_sha256"][name]:
                raise ValueError("Model and metrics are from different training runs")
            models[name] = joblib.load(path)
        except (ImportError, OSError, ValueError, KeyError, EOFError):
            app.logger.exception("Optional model %s could not be loaded", name)
    held_out = {
        "start": report["split_boundaries_utc"][2], "end": report["split_boundaries_utc"][3],
        "models": {name: {key: scores[key] for key in ("mae", "rmse")}
                   for name, scores in {**report["test"], "persistence": report["persistence"]["test"]}.items()},
    }
    return models, report["model_id"], held_out


def parse_hour(value):
    date = datetime.fromisoformat(value)
    if date.tzinfo is None:
        raise ValueError("Expected a UTC offset")
    timestamp = date.astimezone(UTC).timestamp()
    if timestamp % HOUR:
        raise ValueError("Expected an hourly timestamp")
    return int(timestamp)


def read_source(fetch_source):
    try:
        return fetch_source()
    except (requests.RequestException, KeyError, TypeError, ValueError) as error:
        app.logger.warning("%s unavailable (%s)", fetch_source.__name__, type(error).__name__)
        return {}


@app.get("/evaluation")
def evaluation():
    try:
        artifact()  # refuses a report that does not belong to the loaded models
        report = json.loads((ARTIFACTS / "metrics.json").read_text())
        return {key: report[key] for key in (
            "model_id", "seed", "split_rows", "split_boundaries_utc", "data_coverage", "trials", "test",
            "persistence", "evaluation", "research")}
    except (OSError, ValueError, KeyError, EOFError):
        app.logger.exception("Evaluation report could not be loaded")
        return {"error": "Evaluation report unavailable"}, 503


@app.post("/inference")
def inference():
    body = request.get_json(silent=True)
    dates = body.get("dates") if isinstance(body, dict) else None
    names = body.get("models") if isinstance(body, dict) else None
    if not isinstance(dates, list) or not 1 <= len(dates) <= REPLAY_HOURS + 1:
        return {"error": "dates must contain 1 to 25 hourly target timestamps"}, 400
    if (not isinstance(names, list) or not 1 <= len(names) <= len(MODELS)
            or any(name not in MODELS for name in names) or len(set(names)) != len(names)):
        return {"error": "models must contain unique supported model IDs", "supported_models": MODELS}, 400
    try:
        targets = [parse_hour(date) for date in dates]
    except (OverflowError, TypeError, ValueError):
        return {"error": "Each date must be an ISO 8601 timestamp aligned to a UTC hour, with an offset"}, 400

    try:
        models, version, held_out = artifact()
    except (OSError, ValueError, KeyError, EOFError):
        app.logger.exception("Model bundle could not be loaded")
        return {"error": "Model bundle unavailable"}, 503

    current = hour_start()
    supported = [current - REPLAY_HOURS * HOUR <= target <= current + HOUR for target in targets]
    air, weather = {}, {}
    if any(supported):
        with ThreadPoolExecutor(max_workers=2) as pool:
            air, weather = pool.map(read_source, (recent_air, recent_weather))
    rows = []
    sources = []
    for target, available in zip(targets, supported):
        source = target - HOUR
        sources.append(source if available else None)
        rows.append({
            "target_time": datetime.fromtimestamp(target, UTC).isoformat(),
            "input_pm25": pm25(air.get(source)) if available else None,
            "reference_pm25": pm25(air.get(target)) if available and target < current else None,
        })

    predictions = {}
    for name in names:
        if name not in models:
            predictions[name] = [{**row, "predicted_pm25": None} for row in rows]
            continue
        build = change_features if name in CHANGE_MODELS else features
        inputs = {index: build(air, weather, source) for index, source in enumerate(sources) if source is not None}
        inputs = {index: values for index, values in inputs.items() if values is not None}
        values = dict(zip(inputs, predict(name, models[name], list(inputs.values())).tolist())) if inputs else {}
        predictions[name] = [{**row, "predicted_pm25": values.get(index)} for index, row in enumerate(rows)]
    return {"model_version": version, "predictions": predictions, "held_out": held_out}
