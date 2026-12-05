"""Search for improvements over the 28-input gradient boosting model.

Everything here uses the cross-validation folds of experiments.py. The held-out
year is never read: every row used comes from a development fold.

    python improve.py features     # which extra input groups help?
    python improve.py models       # model families and averages on the chosen inputs
    python improve.py trees       # extra trees settings and model size
    python improve.py history     # extra training rows without weather
    python improve.py reduce      # does reducing the chosen inputs help?
    python improve.py blend       # mixing the dashboard model types
    python improve.py tune         # Optuna search for gradient boosting on the chosen inputs

Results are written to results/improve-results.json.
"""
import argparse
import gzip
import json
import warnings

import joblib
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy.optimize import minimize
from sklearn.ensemble import ExtraTreesRegressor, HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.feature_selection import mutual_info_regression
from sklearn.linear_model import Ridge, lasso_path
from sklearn.preprocessing import StandardScaler

import experiments as e
from open_meteo import (
    AIR_MODEL, AIR_UNITS, AIR_URL, ARCHIVE_URL, HOUR, WEATHER_MODEL, WEATHER_UNITS, fetch, hourly,
)

RESULTS = e.OUTPUT / "improve-results.json"
PREDICTIONS = e.ROOT / "evaluation" / "improve"
CURRENT = e.columns_for(["base", "diffs", "clock"])
TREES = {"n_estimators": 100, "min_samples_leaf": 3, "max_features": 0.8}  # chosen in the trees step
WEATHER = ("temperature_2m", "surface_pressure", "dew_point_2m", "wind_u", "wind_v")


def add_features(data):
    f, raw = data.features, data.raw
    groups = {}

    def add(group, name, values):
        f[name] = values
        groups.setdefault(group, []).append(name)

    for name in WEATHER:
        for lag in (1, 3):
            add("weather changes", f"{name}_diff_{lag}h", f[name].diff(lag))
    # The weather forecast for the target hour is known when the PM2.5 forecast is made.
    for name in (*WEATHER, "wind_speed_10m", "precipitation"):
        # A few rows at the edge of a data gap have no next-hour weather; they keep the current value.
        add("target-hour weather", f"{name}_next", f[name].shift(-1).fillna(f[name]))
    for name in AIR_UNITS:
        series = f[name]
        add("longer pollutant changes", f"{name}_diff_3h", series.diff(3))
        add("longer pollutant changes", f"{name}_diff_prev", series.shift(1) - series.shift(2))
    add("ratios", "pm25_share_of_pm10", f["pm2_5"] / (f["pm10"] + 1))
    add("ratios", "pm25_minus_mean_24h", f["pm2_5"] - f["pm25_mean_24h"])
    add("ratios", "humidity_gap", f["temperature_2m"] - f["dew_point_2m"])
    for group in ("season", "wind"):
        groups[group] = list(e.GROUPS[group])
    # Position in the 3-hour UTC cycle of the CAMS source (see the EDA notebook).
    phase = (raw.index.to_numpy() // HOUR) % 3
    for value in range(3):
        add("source cycle position", f"cycle_{value}", (phase == value).astype(float))
    return groups


def rows_are_complete(data, columns):
    for train, validation in data.folds:
        missing = ~np.isfinite(data.matrix(columns, validation)).all(axis=1)
        if missing.any():
            return int(missing.sum())
    return 0


def boosting(parameters):
    return HistGradientBoostingRegressor(**{"early_stopping": False, "random_state": e.SEED, **parameters})


def make(family, parameters):
    if family == "hist_gradient_boosting":
        return boosting(parameters)
    if family == "extra_trees":
        defaults = {"n_estimators": 150, "min_samples_leaf": 3, "max_features": 0.8}
        return ExtraTreesRegressor(**{**defaults, **parameters}, random_state=e.SEED, n_jobs=2)
    if family == "random_forest":
        return RandomForestRegressor(**{**parameters, "random_state": e.SEED, "n_jobs": 2})
    if family == "lightgbm":
        return e.lightgbm(**{**parameters, "n_jobs": 2})
    return e.FAMILIES[family](**parameters)


def fit_fold(family, parameters, x, y, x_validation, offset):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = make(family, parameters).fit(x, y)
        return np.maximum(0, model.predict(x_validation) + offset)


def out_of_fold(data, family, parameters, columns):
    return Parallel(n_jobs=len(data.folds))(
        delayed(fit_fold)(family, parameters, data.matrix(columns, train), data.y[train] - data.current[train],
                          data.matrix(columns, validation), data.current[validation])
        for train, validation in data.folds)


def evaluate(data, predictions):
    actual = [data.y[validation] for _, validation in data.folds]
    scores = [e.score(a, p) for a, p in zip(actual, predictions)]
    now = np.concatenate([data.current[validation] for _, validation in data.folds])
    a, p = np.concatenate(actual), np.concatenate(predictions)
    real, flagged = a - now >= 15, p - now >= 15
    return {"mae": float(np.mean([s["mae"] for s in scores])), "rmse": float(np.mean([s["rmse"] for s in scores])),
            "fold_mae": [round(s["mae"], 3) for s in scores],
            "spike_recall": float((real & flagged).sum() / real.sum()),
            "spike_precision": float((real & flagged).sum() / max(flagged.sum(), 1))}


def show(label, result):
    print(f"{label:55s} MAE {result['mae']:.3f}  RMSE {result['rmse']:.3f}  recall {result['spike_recall']:.2f}  "
          f"folds {result['fold_mae']}", flush=True)


def step_features(data, groups, results):
    tuned = results["tuned"]
    out = {"alone": {}, "greedy": []}

    def run(columns):
        assert not rows_are_complete(data, columns)
        return evaluate(data, out_of_fold(data, "hist_gradient_boosting", tuned["hist_gradient_boosting"], columns))

    out["current (28)"] = best = run(CURRENT)
    show("current (28)", best)
    for group, names in groups.items():
        out["alone"][group] = run(CURRENT + names)
        show(f"+ {group}", out["alone"][group])
    # Greedy forward selection: keep adding the best group while it lowers MAE by more than 0.25%.
    # The source cycle position is reported above but never selected: it exploits how the source is built.
    columns, chosen = list(CURRENT), []
    remaining = [g for g in groups if g != "source cycle position"]
    while remaining:
        trial = {group: run(columns + groups[group]) for group in remaining}
        winner = min(trial, key=lambda group: trial[group]["mae"])
        kept = trial[winner]["mae"] < best["mae"] * 0.9975
        out["greedy"].append({"winner": winner, "kept": kept,
                              "tried": {g: round(r["mae"], 3) for g, r in trial.items()}})
        print(f"greedy: +{winner} -> {trial[winner]['mae']:.3f} (was {best['mae']:.3f}) {'kept' if kept else 'stop'}",
              flush=True)
        if not kept:
            break
        best, columns = trial[winner], columns + groups[winner]
        chosen.append(winner)
        remaining.remove(winner)
    out.update(selected_groups=chosen, columns=columns, selected=best)
    results["features"] = out


def step_models(data, groups, results):
    columns = results["features"]["columns"]
    tuned = results["tuned"]
    families = ("hist_gradient_boosting", "lightgbm", "random_forest", "extra_trees", "mlp")
    PREDICTIONS.mkdir(parents=True, exist_ok=True)
    predictions, out = {}, {}
    for family in families:
        predictions[family] = out_of_fold(data, family, tuned.get(family, {}), columns)
        out[family] = evaluate(data, predictions[family])
        show(family, out[family])
    for members in (("hist_gradient_boosting", "extra_trees"), ("hist_gradient_boosting", "random_forest"),
                    ("hist_gradient_boosting", "lightgbm"), ("hist_gradient_boosting", "extra_trees", "mlp"),
                    ("hist_gradient_boosting", "lightgbm", "extra_trees"),
                    ("hist_gradient_boosting", "lightgbm", "random_forest", "extra_trees", "mlp")):
        name = "average: " + " + ".join(members)
        out[name] = evaluate(data, [np.mean(fold, axis=0) for fold in zip(*(predictions[m] for m in members))])
        show(name, out[name])
    results["models"] = out


def step_trees(data, groups, results):
    """Extra trees settings for the average with gradient boosting, with the size of the saved model."""
    columns = results["features"]["columns"]
    base = out_of_fold(data, "hist_gradient_boosting", results["tuned"]["hist_gradient_boosting"], columns)
    train = data.folds[-1][0]
    x, y = data.matrix(columns, train), data.y[train] - data.current[train]
    out = []
    for parameters in ({"n_estimators": 150, "min_samples_leaf": 3, "max_features": 0.8},
                       {"n_estimators": 100, "min_samples_leaf": 3, "max_features": 0.8},
                       {"n_estimators": 100, "min_samples_leaf": 5, "max_features": 0.8},
                       {"n_estimators": 100, "min_samples_leaf": 10, "max_features": 0.8},
                       {"n_estimators": 100, "min_samples_leaf": 3, "max_features": 0.5},
                       {"n_estimators": 100, "min_samples_leaf": 3, "max_features": 1.0},
                       {"n_estimators": 60, "min_samples_leaf": 5, "max_features": 0.8}):
        trees = out_of_fold(data, "extra_trees", parameters, columns)
        path = e.ROOT / "evaluation" / "size.joblib"
        joblib.dump(make("extra_trees", parameters).fit(x, y), path, compress=3)
        entry = {"parameters": parameters, "size_MB": path.stat().st_size / 1e6, "alone": evaluate(data, trees),
                 "average": evaluate(data, [(a + b) / 2 for a, b in zip(base, trees)])}
        path.unlink()
        print(f"{parameters} size {entry['size_MB']:.1f} MB", flush=True)
        show("  alone", entry["alone"])
        show("  averaged with gradient boosting", entry["average"])
        out.append(entry)
    results["trees"] = out


def step_history(data, groups, results):
    """The final average, with and without extra training rows that have air readings but no weather.

    Open-Meteo has CAMS air quality from August 2022 but this weather model only from 2024. Both tree models
    accept missing values. Validation rows are the same in both runs.
    """
    path = e.ROOT / "evaluation" / "archive-2022-2023.json.gz"
    if not path.exists():
        dates = {"start_date": "2022-08-01", "end_date": "2023-12-31"}
        payload = {"air": fetch(AIR_URL, AIR_UNITS, domains=AIR_MODEL, read_timeout=180, **dates),
                   "weather": fetch(ARCHIVE_URL, WEATHER_UNITS, models=WEATHER_MODEL, read_timeout=180, **dates)}
        path.write_bytes(gzip.compress(json.dumps(payload, sort_keys=True).encode(), mtime=0))
    payload = json.loads(gzip.decompress(path.read_bytes()))
    old = [pd.DataFrame.from_dict(hourly(payload[key], units), orient="index", columns=list(units))
           for key, units in (("air", AIR_UNITS), ("weather", WEATHER_UNITS))]
    raw = pd.concat([old[0].join(old[1], how="outer"), data.raw]).astype(float)
    raw = raw.reindex(range(raw.index.min(), raw.index.max() + HOUR, HOUR))
    original, e.load = e.load, lambda: raw
    longer = e.Data()
    e.load = original
    add_features(longer)
    columns = results["features"]["columns"]
    air_only = [c for c in columns if c.startswith(("pm", "sulphur", "nitrogen", "carbon", "ozone"))]
    complete = np.isfinite(longer.matrix(air_only, slice(None))).all(axis=1) & np.isfinite(longer.y)
    extra = complete & ~longer.usable.to_numpy()
    parameters = results["tune"]["best"]["parameters"]
    out = {}
    for label, augment in (("2024 onwards, complete rows", False), ("plus rows without weather", True)):
        folds = []
        for (train, validation), start in zip(longer.folds, e.FOLD_EDGES):
            if augment:
                train = np.union1d(train, np.flatnonzero(extra & (longer.time < start - e.GAP)))
            folds.append((train, validation))
        longer_folds, longer.folds = longer.folds, folds
        first = out_of_fold(longer, "hist_gradient_boosting", parameters, columns)
        second = out_of_fold(longer, "extra_trees", TREES, columns)
        out[label] = {"train_rows_last_fold": len(folds[-1][0]),
                      "gradient boosting": evaluate(longer, first), "extra trees": evaluate(longer, second),
                      "average": evaluate(longer, [(a + b) / 2 for a, b in zip(first, second)])}
        longer.folds = longer_folds
        for name in ("gradient boosting", "extra trees", "average"):
            show(f"{label}: {name}", out[label][name])
    results["history"] = out


def step_reduce(data, groups, results):
    """Does reducing the chosen inputs help gradient boosting or the ensemble?

    Rankings are computed on each fold's training rows only. PCA is not repeated: it was rejected earlier.
    """
    columns = results["features"]["columns"]
    parameters = results["tune"]["best"]["parameters"]
    pairs = {name: [f"{pollutant}_{name}" for pollutant in AIR_UNITS] for name in ("diff_1h", "diff_3h", "diff_prev")}
    blocks = {
        "current weather": [c for c in WEATHER_UNITS], "older PM2.5 values": [c for c in columns if c.startswith("pm25_lag")
                                                                             or c == "pm25_mean_24h"],
        "one-hour changes": pairs["diff_1h"], "three-hour changes": pairs["diff_3h"],
        "previous-hour changes": pairs["diff_prev"], "clock": list(e.GROUPS["clock"]),
        "ratios": groups["ratios"], "target-hour weather": groups["target-hour weather"], "day of year": groups["season"],
    }

    ranks = []
    for train, _ in data.folds:
        x, y = data.matrix(columns, train), data.y[train] - data.current[train]
        scaled = StandardScaler().fit_transform(x)
        path = lasso_path(scaled, y - y.mean(), alphas=100, eps=1e-4)[1]
        active = np.abs(path) > 0
        entry = np.where(active.any(1), active.argmax(1), path.shape[1])
        booster = e.lightgbm(n_estimators=600, learning_rate=0.03, num_leaves=63, objective="l1",
                             importance_type="gain").fit(x, y)
        ranks.append({"lasso": np.lexsort((-np.abs(path[:, -1]), entry)),
                      "mutual information": np.argsort(-mutual_info_regression(scaled, y, random_state=e.SEED)),
                      "boosting gain": np.argsort(-booster.feature_importances_)})

    def fixed(names):
        return [[columns.index(name) for name in names]] * len(data.folds)

    methods = {"all 52": fixed(columns)}
    for label, names in blocks.items():
        methods[f"without {label}"] = fixed([c for c in columns if c not in names])
    for limit in (0.95, 0.99):
        chosen = []
        for train, _ in data.folds:
            matrix = np.abs(np.corrcoef(data.matrix(columns, train), rowvar=False))
            keep = []
            for j in range(len(columns)):
                if all(matrix[j, k] <= limit for k in keep):
                    keep.append(j)
            chosen.append(keep)
        methods[f"correlation < {limit}"] = chosen
    for ranker in ("lasso", "mutual information", "boosting gain"):
        for k in (20, 30, 40):
            methods[f"{ranker}, top {k}"] = [sorted(fold[ranker][:k]) for fold in ranks]

    def run(family, family_parameters, chosen):
        jobs = []
        for (train, validation), index in zip(data.folds, chosen):
            names = [columns[i] for i in index]
            jobs.append(delayed(fit_fold)(family, family_parameters, data.matrix(names, train),
                                          data.y[train] - data.current[train], data.matrix(names, validation),
                                          data.current[validation]))
        return Parallel(n_jobs=len(jobs))(jobs)

    out = {}
    for label, chosen in methods.items():
        first = run("hist_gradient_boosting", parameters, chosen)
        second = run("extra_trees", TREES, chosen)
        out[label] = {"inputs": float(np.mean([len(index) for index in chosen])),
                      "gradient boosting": evaluate(data, first),
                      "ensemble": evaluate(data, [(a + b) / 2 for a, b in zip(first, second)])}
        print(f"{label:36s} inputs {out[label]['inputs']:5.1f}  gradient boosting "
              f"{out[label]['gradient boosting']['mae']:.3f}  ensemble {out[label]['ensemble']['mae']:.3f}", flush=True)
    results["reduce"] = out


def step_blend(data, groups, results):
    """Can mixing the dashboard model types beat the ensemble?

    Weights and the stacking model for a fold are learned only from the predictions of earlier folds, so
    every method is scored on folds 2 to 5.
    """
    columns = results["features"]["columns"]
    base = e.GROUPS["base"]
    members = {
        "gradient boosting": out_of_fold(data, "hist_gradient_boosting", results["tune"]["best"]["parameters"], columns),
        "extra trees": out_of_fold(data, "extra_trees", TREES, columns),
    }
    # Linear regression and random forest as the dashboard runs them: 16 inputs, predicting the level.
    for name, family, parameters in (("linear regression", "linear_regression", {}),
                                     ("random forest", "random_forest", {"n_estimators": 80, "max_depth": 12})):
        members[name] = Parallel(n_jobs=len(data.folds))(
            delayed(fit_fold)(family, parameters, data.matrix(base, train), data.y[train],
                              data.matrix(base, validation), 0) for train, validation in data.folds)
    actual = [data.y[validation] for _, validation in data.folds]

    def later(predictions):
        errors = [e.score(a, p) for a, p in zip(actual[1:], predictions)]
        return {"mae": float(np.mean([s["mae"] for s in errors])), "rmse": float(np.mean([s["rmse"] for s in errors])),
                "fold_mae": [round(s["mae"], 3) for s in errors]}

    def combine(names, method):
        predictions, weights = [], []
        for k in range(1, len(data.folds)):
            past = np.column_stack([np.concatenate(members[n][:k]) for n in names])
            now = np.column_stack([members[n][k] for n in names])
            target = np.concatenate(actual[:k])
            if method == "average":
                weight = np.full(len(names), 1 / len(names))
                mixed = now @ weight
            elif method == "weighted":
                # Non-negative weights summing to one that minimise absolute error on earlier folds.
                loss = lambda w: np.abs(past @ (w / w.sum()) - target).mean()
                found = [minimize(loss, start, bounds=[(1e-6, 1)] * len(names), method="Powell")
                         for start in (np.full(len(names), 0.5), np.linspace(1, 0.1, len(names)))]
                weight = min(found, key=lambda r: r.fun).x
                weight = weight / weight.sum()
                mixed = now @ weight
            else:  # stacking: a ridge model on the members' predicted changes
                current = np.concatenate([data.current[v] for _, v in data.folds[:k]])
                model = Ridge(alpha=10).fit(past - current[:, None], target - current)
                present = data.current[data.folds[k][1]]
                mixed = model.predict(now - present[:, None]) + present
                weight = model.coef_
            predictions.append(np.maximum(0, mixed))
            weights.append(weight)
        return {**later(predictions), "weights": dict(zip(names, np.mean(weights, axis=0).round(3).tolist()))}

    out = {name: later(values[1:]) for name, values in members.items()}
    out["current ensemble (gradient boosting + extra trees)"] = combine(("gradient boosting", "extra trees"), "average")
    dashboard = ("linear regression", "random forest", "gradient boosting")
    for method in ("average", "weighted", "stacking"):
        out[f"{method}: the three dashboard types"] = combine(dashboard, method)
        out[f"{method}: those plus extra trees"] = combine((*dashboard, "extra trees"), method)
    for name, result in out.items():
        print(f"{name:55s} MAE {result['mae']:.3f}  RMSE {result['rmse']:.3f}  folds {result['fold_mae']}  "
              f"{result.get('weights', '')}", flush=True)
    results["blend"] = out


def step_tune(data, groups, results, trials):
    import optuna
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    columns = results["features"]["columns"]
    log = []

    def objective(trial):
        parameters = e.space(trial, "hist_gradient_boosting")
        result = evaluate(data, out_of_fold(data, "hist_gradient_boosting", parameters, columns))
        log.append({"parameters": parameters, **result})
        show(f"trial {len(log)}", result)
        return result["mae"]

    study = optuna.create_study(direction="minimize", sampler=optuna.samplers.TPESampler(seed=e.SEED))
    study.enqueue_trial(results["tuned"]["hist_gradient_boosting"])
    study.optimize(objective, n_trials=trials)
    best = min(log, key=lambda entry: entry["mae"])
    show("best", best)
    print(best["parameters"])
    results["tune"] = {"best": best, "trials": log}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Search for model improvements with cross-validation.")
    parser.add_argument("step", choices=("features", "models", "trees", "tune", "history", "reduce", "blend"))
    parser.add_argument("--trials", type=int, default=30)
    args = parser.parse_args()
    data = e.Data()
    groups = add_features(data)
    results = json.loads(RESULTS.read_text()) if RESULTS.exists() else {}
    theirs = json.loads(e.RESULTS.read_text())["tune"]
    results["tuned"] = {name: entry["best"]["parameters"] for name, entry in theirs.items()}
    if args.step == "tune":
        step_tune(data, groups, results, args.trials)
    else:
        {"features": step_features, "models": step_models, "trees": step_trees, "history": step_history, "reduce": step_reduce, "blend": step_blend}[args.step](data, groups, results)
    RESULTS.write_text(json.dumps(results, indent=2) + "\n")
