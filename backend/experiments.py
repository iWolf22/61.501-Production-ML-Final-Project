"""Model-development experiments for the Beijing PM2.5 forecaster.

This script is separate from train.py so the deployed pipeline is untouched.
It works from a saved 2024-2026 data snapshot. Steps 2 to 7 only use
expanding-window cross-validation on the development period. The held-out
test year is scored only by the separate `test` step, which must be asked
for by name and is meant to be run once, after the models are chosen.

    python experiments.py                      # run every step in order
    python experiments.py baseline data        # run selected steps
    python experiments.py tune --trials 60
    python experiments.py test                 # final held-out evaluation

Steps: baseline, data, features, target, families, tune, then test.
Results are written to results/ after each step.
"""
import argparse
import gzip
import json
import time
import warnings
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import LassoCV, LinearRegression, RidgeCV
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from open_meteo import (
    AIR_MODEL, AIR_UNITS, AIR_URL, ARCHIVE_URL, BASE_FEATURES, HOUR, WEATHER_MODEL,
    WEATHER_UNITS, fetch, hourly,
)

ROOT = Path(__file__).resolve().parent
OUTPUT = ROOT / "results"
SNAPSHOT = ROOT / "evaluation" / "archive-2024-2026.json.gz"
RESULTS = OUTPUT / "results.json"
DATES = {"start_date": "2024-01-01", "end_date": "2026-11-30"}
BEIJING = ZoneInfo("Asia/Shanghai")
SEED = 21
THREADS = 8          # threads per model fit
WINDOW = 24          # hours of history given to the sequence model
GAP = 24 * HOUR      # hours dropped between training and validation rows


def epoch(year, month, day=1):
    return int(datetime(year, month, day, tzinfo=BEIJING).timestamp())


# Development period (cross-validated) and held-out test year (never scored here).
DEV_START, CV_START, TEST_START, TEST_END = epoch(2024, 1), epoch(2025, 1), epoch(2025, 12), epoch(2026, 12)
N_FOLDS = 5
FOLD_EDGES = [int(edge) // HOUR * HOUR for edge in np.linspace(CV_START, TEST_START, N_FOLDS + 1)]

RAW = [*AIR_UNITS, *WEATHER_UNITS]
POLLUTANTS = list(AIR_UNITS)
GROUPS = {
    "base": BASE_FEATURES,
    "clock": ["hour_sin", "hour_cos", "hour_sin2", "hour_cos2", "dow_sin", "dow_cos"],
    "season": ["doy_sin", "doy_cos"],
    "lags": ["pm25_lag_2h", "pm25_lag_6h", "pm25_lag_12h", "pm25_mean_6h",
             "pm25_std_24h", "pm25_min_24h", "pm25_max_24h"],
    "diffs": [f"{name}_diff_1h" for name in POLLUTANTS],
    "wind": ["wind_u", "wind_v"],
}
SEQUENCE = [*RAW, "hour_sin", "hour_cos"]


# ---------------------------------------------------------------- data

def load():
    """Return the raw hourly table on a complete hourly index (NaN where missing)."""
    if not SNAPSHOT.exists():
        SNAPSHOT.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "air": fetch(AIR_URL, AIR_UNITS, domains=AIR_MODEL, read_timeout=180, **DATES),
            "weather": fetch(ARCHIVE_URL, WEATHER_UNITS, models=WEATHER_MODEL, read_timeout=180, **DATES),
        }
        SNAPSHOT.write_bytes(gzip.compress(json.dumps(payload, sort_keys=True).encode(), mtime=0))
    payload = json.loads(gzip.decompress(SNAPSHOT.read_bytes()))
    air = pd.DataFrame.from_dict(hourly(payload["air"], AIR_UNITS), orient="index", columns=list(AIR_UNITS))
    weather = pd.DataFrame.from_dict(hourly(payload["weather"], WEATHER_UNITS), orient="index",
                                     columns=list(WEATHER_UNITS))
    index = range(min(air.index.min(), weather.index.min()), max(air.index.max(), weather.index.max()) + HOUR, HOUR)
    return air.join(weather, how="outer").reindex(index).astype(float)


def build(raw):
    """Return (features, target, usable) for every source hour.

    A row at hour t holds what is known at t; the target is PM2.5 at t + 1 h.
    `usable` marks rows where every feature group, the target and the
    24-hour raw window are complete, so all experiments share the same rows.
    """
    pm = raw["pm2_5"].where(raw["pm2_5"] >= 0)
    f = raw.copy()
    f["pm2_5"] = pm
    for lag in (1, 2, 3, 6, 12, 24):
        f[f"pm25_lag_{lag}h"] = pm.shift(lag)
    f["pm25_mean_24h"] = pm.rolling(24).mean()
    f["pm25_mean_6h"] = pm.rolling(6).mean()
    f["pm25_std_24h"] = pm.rolling(24).std()
    f["pm25_min_24h"] = pm.rolling(24).min()
    f["pm25_max_24h"] = pm.rolling(24).max()
    for name in POLLUTANTS:
        f[f"{name}_diff_1h"] = f[name].diff()
    direction = np.deg2rad(raw["wind_direction_10m"])
    f["wind_u"] = -raw["wind_speed_10m"] * np.sin(direction)
    f["wind_v"] = -raw["wind_speed_10m"] * np.cos(direction)
    local = pd.to_datetime(raw.index.to_numpy() + 8 * HOUR, unit="s")
    for name, value, period in (("hour", local.hour, 24), ("dow", local.day_of_week, 7),
                                ("doy", local.day_of_year, 365.25)):
        f[f"{name}_sin"] = np.sin(2 * np.pi * value / period)
        f[f"{name}_cos"] = np.cos(2 * np.pi * value / period)
    f["hour_sin2"] = np.sin(4 * np.pi * local.hour / 24)
    f["hour_cos2"] = np.cos(4 * np.pi * local.hour / 24)
    target = pm.shift(-1)
    window = raw[RAW].notna().all(axis=1).rolling(WINDOW).sum() == WINDOW
    columns = [name for group in GROUPS.values() for name in group]
    usable = f[columns].notna().all(axis=1) & target.notna() & window
    return f, target, usable


class Data:
    def __init__(self):
        self.raw = load()
        self.features, self.target, self.usable = build(self.raw)
        self.time = self.features.index.to_numpy()
        self.y = self.target.to_numpy()
        self.current = self.features["pm2_5"].to_numpy()
        self.sequence = self.features[SEQUENCE].to_numpy(dtype=np.float32)
        usable = self.usable.to_numpy()
        self.folds = []
        for start, end in zip(FOLD_EDGES, FOLD_EDGES[1:]):
            train = usable & (self.time >= DEV_START) & (self.time < start - GAP)
            validation = usable & (self.time >= start) & (self.time < end)
            self.folds.append((np.flatnonzero(train), np.flatnonzero(validation)))

    def matrix(self, columns, rows):
        return self.features[columns].to_numpy()[rows]

    def windows(self, rows):
        offsets = np.arange(-WINDOW + 1, 1)
        return self.sequence[rows[:, None] + offsets]

    def summary(self):
        usable = self.usable.to_numpy()
        def day(t):
            return datetime.fromtimestamp(t, BEIJING).date().isoformat()
        return {
            "hours": len(self.time), "usable_rows": int(usable.sum()),
            "development_rows": int((usable & (self.time < TEST_START)).sum()),
            "held_out_test_rows": int((usable & (self.time >= TEST_START) & (self.time < TEST_END)).sum()),
            "held_out_test": [day(TEST_START), day(TEST_END)],
            "folds": [{"train_rows": len(train), "validation_rows": len(validation),
                       "validation": [day(start), day(end)]}
                      for (train, validation), start, end in zip(self.folds, FOLD_EDGES, FOLD_EDGES[1:])],
        }


# ---------------------------------------------------------------- models

class GRURegressor:
    """GRU over the last 24 hours of raw inputs. Predicts the one-hour change."""

    def __init__(self, hidden=64, layers=1, dropout=0.0, lr=1e-3, epochs=40, batch=256, seed=SEED):
        self.hidden, self.layers, self.dropout, self.lr = hidden, layers, dropout, lr
        self.epochs, self.batch, self.seed = epochs, batch, seed

    def fit(self, x, y):
        import torch
        from torch import nn
        torch.manual_seed(self.seed)
        torch.set_num_threads(THREADS)
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.mean, self.std = x.mean((0, 1)), x.std((0, 1)) + 1e-6
        self.scale = float(y.std()) + 1e-6
        hidden, layers, dropout = self.hidden, self.layers, self.dropout

        class Net(nn.Module):
            def __init__(self, width):
                super().__init__()
                self.gru = nn.GRU(width, hidden, layers, batch_first=True,
                                  dropout=dropout if layers > 1 else 0.0)
                self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(hidden, 1))

            def forward(self, inputs):
                return self.head(self.gru(inputs)[0][:, -1]).squeeze(-1)

        self.net = Net(x.shape[2]).to(self.device)
        inputs = torch.tensor((x - self.mean) / self.std, dtype=torch.float32, device=self.device)
        targets = torch.tensor(y / self.scale, dtype=torch.float32, device=self.device)
        cut = int(len(inputs) * 0.85)  # the most recent 15% is used for early stopping
        optimiser = torch.optim.Adam(self.net.parameters(), lr=self.lr)
        loss_fn = nn.SmoothL1Loss()
        best, best_state, stale = float("inf"), None, 0
        generator = torch.Generator(device="cpu").manual_seed(self.seed)
        for _ in range(self.epochs):
            self.net.train()
            order = torch.randperm(cut, generator=generator).to(self.device)
            for start in range(0, cut, self.batch):
                rows = order[start:start + self.batch]
                optimiser.zero_grad()
                loss_fn(self.net(inputs[rows]), targets[rows]).backward()
                optimiser.step()
            self.net.eval()
            with torch.no_grad():
                held = float((self.net(inputs[cut:]) - targets[cut:]).abs().mean())
            if held < best - 1e-4:
                best, stale = held, 0
                best_state = {key: value.clone() for key, value in self.net.state_dict().items()}
            else:
                stale += 1
                if stale >= 6:
                    break
        self.net.load_state_dict(best_state)
        return self

    def predict(self, x):
        import torch
        self.net.eval()
        with torch.no_grad():
            inputs = torch.tensor((x - self.mean) / self.std, dtype=torch.float32, device=self.device)
            return self.net(inputs).cpu().numpy() * self.scale


def lightgbm(**parameters):
    from lightgbm import LGBMRegressor
    return LGBMRegressor(**{"random_state": SEED, "n_jobs": THREADS, "verbose": -1, **parameters})


def xgboost(**parameters):
    from xgboost import XGBRegressor
    return XGBRegressor(**{"random_state": SEED, "n_jobs": THREADS, **parameters})


def mlp(**parameters):
    return make_pipeline(StandardScaler(), MLPRegressor(**{
        "hidden_layer_sizes": (64, 32), "early_stopping": True, "max_iter": 300, "random_state": SEED, **parameters}))


FAMILIES = {
    "linear_regression": lambda **p: make_pipeline(StandardScaler(), LinearRegression()),
    "ridge": lambda **p: make_pipeline(StandardScaler(), RidgeCV(alphas=np.logspace(-3, 3, 25))),
    "lasso": lambda **p: make_pipeline(StandardScaler(), LassoCV(alphas=40, max_iter=5000, random_state=SEED)),
    "random_forest": lambda **p: RandomForestRegressor(**{
        "n_estimators": 200, "min_samples_leaf": 3, "random_state": SEED, "n_jobs": THREADS, **p}),
    "hist_gradient_boosting": lambda **p: HistGradientBoostingRegressor(**{"random_state": SEED, **p}),
    "lightgbm": lightgbm,
    "xgboost": xgboost,
    "mlp": mlp,
    "gru": lambda **p: GRURegressor(**p),
}


# ---------------------------------------------------------------- evaluation

def score(actual, predicted):
    error = predicted - actual
    return {"mae": float(np.abs(error).mean()), "rmse": float((error ** 2).mean() ** 0.5)}


def run_fold(data, family, parameters, columns, delta, train, validation):
    sequence = family == "gru"
    x_train = data.windows(train) if sequence else data.matrix(columns, train)
    x_validation = data.windows(validation) if sequence else data.matrix(columns, validation)
    delta = delta or sequence
    offset_train = data.current[train] if delta else 0
    offset_validation = data.current[validation] if delta else 0
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = FAMILIES[family](**parameters).fit(x_train, data.y[train] - offset_train)
        predicted = np.maximum(0, model.predict(x_validation) + offset_validation)
    return score(data.y[validation], predicted)


def cross_validate(data, family, columns=None, delta=False, parameters=None, folds=None, train_before=None):
    """Mean expanding-window CV score. `train_before` caps the training rows (step 3)."""
    folds = data.folds if folds is None else folds
    if train_before is not None:
        folds = [(train[data.time[train] < train_before], validation) for train, validation in folds]
    jobs = 1 if family == "gru" else len(folds)
    scores = Parallel(n_jobs=jobs)(
        delayed(run_fold)(data, family, parameters or {}, columns, delta, train, validation)
        for train, validation in folds)
    return {"mae": float(np.mean([s["mae"] for s in scores])),
            "rmse": float(np.mean([s["rmse"] for s in scores])),
            "fold_mae": [round(s["mae"], 3) for s in scores]}


def persistence(data, folds=None):
    scores = [score(data.y[validation], data.current[validation])
              for _, validation in (data.folds if folds is None else folds)]
    return {"mae": float(np.mean([s["mae"] for s in scores])),
            "rmse": float(np.mean([s["rmse"] for s in scores])),
            "fold_mae": [round(s["mae"], 3) for s in scores]}


def columns_for(groups):
    return [name for group in groups for name in GROUPS[group]]


def show(label, result):
    print(f"  {label:58s} MAE {result['mae']:6.3f}  RMSE {result['rmse']:6.3f}  folds {result['fold_mae']}", flush=True)


# ---------------------------------------------------------------- steps

def step_baseline(data, results, args):
    """Step 2: the existing two models and persistence under the new protocol."""
    out = {"persistence": persistence(data)}
    show("persistence", out["persistence"])
    for name, family, parameters in (
            ("linear_regression", "linear_regression", {}),
            ("random_forest_depth12", "random_forest", {"n_estimators": 80, "max_depth": 12, "min_samples_leaf": 1})):
        out[name] = cross_validate(data, family, GROUPS["base"], parameters=parameters)
        show(name, out[name])
    results["baseline"] = out


def step_data(data, results, args):
    """Step 3: does training on more than 2024 help? Same validation folds, capped training rows."""
    folds = data.folds[1:]  # fold 1 only ever has 2024 to train on
    out = {}
    for name, family, parameters in (
            ("linear_regression", "linear_regression", {}),
            ("random_forest_depth12", "random_forest", {"n_estimators": 80, "max_depth": 12, "min_samples_leaf": 1}),
            ("hist_gradient_boosting", "hist_gradient_boosting", {})):
        for label, cap in (("2024_only", CV_START), ("all_history", None)):
            key = f"{name}/{label}"
            out[key] = cross_validate(data, family, GROUPS["base"], parameters=parameters, folds=folds,
                                      train_before=cap)
            show(key, out[key])
    results["data"] = out


def step_features(data, results, args):
    """Step 4: add each feature group alone, then greedy forward selection."""
    reference = ("hist_gradient_boosting", "ridge")
    out = {"alone": {}, "greedy": []}
    base = {family: cross_validate(data, family, GROUPS["base"]) for family in reference}
    for family in reference:
        show(f"base [{family}]", base[family])
    out["alone"]["base"] = base
    extra = [group for group in GROUPS if group != "base"]
    for group in extra:
        out["alone"][f"base+{group}"] = {
            family: cross_validate(data, family, columns_for(["base", group])) for family in reference}
        for family in reference:
            show(f"base+{group} [{family}]", out["alone"][f"base+{group}"][family])
    # Greedy forward selection on gradient boosting: keep the best group while it helps by > 0.25%.
    chosen, best, remaining = ["base"], base["hist_gradient_boosting"]["mae"], list(extra)
    while remaining:
        trial = {group: cross_validate(data, "hist_gradient_boosting", columns_for([*chosen, group]))
                 for group in remaining}
        winner = min(trial, key=lambda group: trial[group]["mae"])
        kept = trial[winner]["mae"] < best * 0.9975
        out["greedy"].append({"tried": {group: round(trial[group]["mae"], 3) for group in remaining},
                              "winner": winner, "kept": kept})
        print(f"  greedy: +{winner} -> {trial[winner]['mae']:.3f} (was {best:.3f}) {'kept' if kept else 'stop'}",
              flush=True)
        if not kept:
            break
        chosen.append(winner)
        remaining.remove(winner)
        best = trial[winner]["mae"]
    out["selected_groups"] = chosen
    results["features"] = out


def step_target(data, results, args):
    """Step 5: predict the level, or the one-hour change added back to the current value."""
    columns = columns_for(results["features"]["selected_groups"])
    out = {}
    for family in ("ridge", "random_forest", "hist_gradient_boosting"):
        for label, delta in (("level", False), ("change", True)):
            out[f"{family}/{label}"] = cross_validate(data, family, columns, delta=delta)
            show(f"{family}/{label}", out[f"{family}/{label}"])
    wins = sum(out[f"{family}/change"]["mae"] < out[f"{family}/level"]["mae"]
               for family in ("ridge", "random_forest", "hist_gradient_boosting"))
    out["selected_target"] = "change" if wins >= 2 else "level"
    results["target"] = out


def step_families(data, results, args):
    """Step 6: every model family at default settings on the selected features and target."""
    columns = columns_for(results["features"]["selected_groups"])
    delta = results["target"]["selected_target"] == "change"
    out = {}
    for family in FAMILIES:
        started = time.time()
        out[family] = cross_validate(data, family, columns, delta=delta)
        out[family]["seconds"] = round(time.time() - started, 1)
        show(family, out[family])
    results["families"] = out


def space(trial, family):
    if family == "lightgbm":
        return {"n_estimators": trial.suggest_int("n_estimators", 200, 1500, step=100),
                "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.2, log=True),
                "num_leaves": trial.suggest_int("num_leaves", 8, 128, log=True),
                "min_child_samples": trial.suggest_int("min_child_samples", 5, 100, log=True),
                "subsample": trial.suggest_float("subsample", 0.6, 1.0), "subsample_freq": 1,
                "colsample_bytree": trial.suggest_float("colsample_bytree", 0.5, 1.0),
                "reg_lambda": trial.suggest_float("reg_lambda", 1e-3, 30, log=True),
                "objective": trial.suggest_categorical("objective", ["l2", "l1", "huber"])}
    if family == "xgboost":
        return {"n_estimators": trial.suggest_int("n_estimators", 200, 1500, step=100),
                "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.2, log=True),
                "max_depth": trial.suggest_int("max_depth", 3, 10),
                "min_child_weight": trial.suggest_float("min_child_weight", 1, 50, log=True),
                "subsample": trial.suggest_float("subsample", 0.6, 1.0),
                "colsample_bytree": trial.suggest_float("colsample_bytree", 0.5, 1.0),
                "reg_lambda": trial.suggest_float("reg_lambda", 1e-3, 30, log=True),
                "objective": trial.suggest_categorical(
                    "objective", ["reg:squarederror", "reg:absoluteerror", "reg:pseudohubererror"])}
    if family == "hist_gradient_boosting":
        return {"max_iter": trial.suggest_int("max_iter", 100, 1500, step=100),
                "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.2, log=True),
                "max_leaf_nodes": trial.suggest_int("max_leaf_nodes", 8, 128, log=True),
                "min_samples_leaf": trial.suggest_int("min_samples_leaf", 5, 100, log=True),
                "l2_regularization": trial.suggest_float("l2_regularization", 1e-3, 30, log=True),
                "max_features": trial.suggest_float("max_features", 0.5, 1.0),
                "loss": trial.suggest_categorical("loss", ["squared_error", "absolute_error"])}
    if family == "random_forest":
        return {"n_estimators": trial.suggest_int("n_estimators", 100, 500, step=100),
                "max_depth": trial.suggest_int("max_depth", 6, 30),
                "min_samples_leaf": trial.suggest_int("min_samples_leaf", 1, 30, log=True),
                "max_features": trial.suggest_float("max_features", 0.2, 1.0)}
    if family == "mlp":
        width = trial.suggest_categorical("width", [32, 64, 128, 256])
        depth = trial.suggest_int("depth", 1, 3)
        return {"hidden_layer_sizes": (width,) * depth,
                "alpha": trial.suggest_float("alpha", 1e-6, 1e-1, log=True),
                "learning_rate_init": trial.suggest_float("learning_rate_init", 1e-4, 1e-2, log=True)}
    if family == "gru":
        return {"hidden": trial.suggest_categorical("hidden", [32, 64, 128]),
                "layers": trial.suggest_int("layers", 1, 2),
                "dropout": trial.suggest_float("dropout", 0.0, 0.4),
                "lr": trial.suggest_float("lr", 3e-4, 5e-3, log=True)}
    raise ValueError(f"No search space for {family}")


def step_tune(data, results, args):
    """Step 7: Optuna search for the best families from step 6. Every trial is logged."""
    import optuna
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    columns = columns_for(results["features"]["selected_groups"])
    delta = results["target"]["selected_target"] == "change"
    tunable = [family for family in results["families"] if family not in ("linear_regression", "ridge", "lasso")]
    ranked = sorted(tunable, key=lambda family: results["families"][family]["mae"])
    chosen = args.families or ranked[:3]
    out = results.get("tune", {})
    for family in chosen:
        log = []

        def objective(trial, family=family, log=log):
            parameters = space(trial, family)
            result = cross_validate(data, family, columns, delta=delta, parameters=parameters)
            trial.set_user_attr("rmse", result["rmse"])
            log.append({"parameters": parameters, **result})
            return result["mae"]

        started = time.time()
        study = optuna.create_study(direction="minimize", sampler=optuna.samplers.TPESampler(seed=SEED))
        study.optimize(objective, n_trials=args.gru_trials if family == "gru" else args.trials)
        best = min(log, key=lambda entry: entry["mae"])
        out[family] = {"default": results["families"][family], "best": best, "trials": log,
                       "seconds": round(time.time() - started, 1)}
        show(f"{family} default", results["families"][family])
        show(f"{family} tuned ({len(log)} trials)", best)
        print(f"    {best['parameters']}", flush=True)
        results["tune"] = out
        save(results)


def step_test(data, results, args):
    """Step 8: train the chosen models on the whole development period and score the held-out year once."""
    from sklearn.inspection import permutation_importance
    usable = data.usable.to_numpy()
    train = np.flatnonzero(usable & (data.time >= DEV_START) & (data.time < TEST_START - GAP))
    test = np.flatnonzero(usable & (data.time >= TEST_START) & (data.time < TEST_END))
    selected = columns_for(results["features"]["selected_groups"])
    delta = results["target"]["selected_target"] == "change"
    tuned = {family: entry["best"]["parameters"] for family, entry in results["tune"].items()}
    original_forest = {"n_estimators": 80, "max_depth": 12, "min_samples_leaf": 1}
    # name, family, parameters, columns, predicts the change
    candidates = [
        ("original_linear_regression", "linear_regression", {}, GROUPS["base"], False),
        ("original_random_forest", "random_forest", original_forest, GROUPS["base"], False),
        ("linear_regression", "linear_regression", {}, selected, delta),
        *((f"tuned_{family}", family, parameters, selected, delta) for family, parameters in tuned.items()),
    ]
    actual, current = data.y[test], data.current[test]
    target_local = pd.to_datetime(data.time[test] + HOUR + 8 * HOUR, unit="s")
    predictions = {"persistence": current}
    fitted = {}
    for name, family, parameters, columns, change in candidates:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            model = FAMILIES[family](**parameters).fit(
                data.matrix(columns, train), data.y[train] - (data.current[train] if change else 0))
            predictions[name] = np.maximum(0, model.predict(data.matrix(columns, test)) + (current if change else 0))
        fitted[name] = (model, columns, change)
    levels = pd.cut(actual, [-np.inf, 35, 75, 150, np.inf], labels=["0-35", "35-75", "75-150", "150+"])
    out = {"train_rows": len(train), "test_rows": len(test), "models": {}}
    for name, predicted in predictions.items():
        error = pd.Series(np.abs(predicted - actual))
        out["models"][name] = {
            **score(actual, predicted),
            "bias": float((predicted - actual).mean()),
            "mae_by_target_hour": error.groupby(target_local.hour).mean().round(3).to_dict(),
            "mae_by_month": error.groupby(target_local.strftime("%Y-%m")).mean().round(3).to_dict(),
            "mae_by_actual_level": error.groupby(np.asarray(levels)).mean().round(3).to_dict(),
        }
        show(name, {**out["models"][name], "fold_mae": ""})
    out["rows_by_actual_level"] = pd.Series(np.asarray(levels)).value_counts().to_dict()
    # Permutation importance on the test year for the model that won cross-validation.
    best = "tuned_" + min(tuned, key=lambda family: results["tune"][family]["best"]["mae"])
    model, columns, change = fitted[best]
    importance = permutation_importance(
        model, data.matrix(columns, test), actual - (current if change else 0),
        scoring="neg_mean_absolute_error", n_repeats=5, random_state=SEED, n_jobs=4)
    ranked = sorted(zip(columns, importance.importances_mean), key=lambda item: -item[1])
    out["selected_model"] = best
    out["permutation_importance_mae"] = {name: round(float(value), 4) for name, value in ranked}
    print(f"  importance for {best}: " + ", ".join(f"{name} {value:.2f}" for name, value in ranked[:10]), flush=True)
    OUTPUT.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"target_epoch": data.time[test] + HOUR, "cams_pm25": actual, **predictions}).round(4).to_csv(
        OUTPUT / "held-out-predictions.csv", index=False)
    results["test"] = out


STEPS = {"baseline": step_baseline, "data": step_data, "features": step_features,
         "target": step_target, "families": step_families, "tune": step_tune}
FINAL = {"test": step_test}  # only runs when asked for by name


def save(results):
    OUTPUT.mkdir(parents=True, exist_ok=True)
    RESULTS.write_text(json.dumps(results, indent=2, default=list) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Cross-validated model-development experiments.")
    parser.add_argument("steps", nargs="*", choices=[*STEPS, *FINAL, []], help="Steps to run (default: all).")
    parser.add_argument("--trials", type=int, default=40, help="Optuna trials per family.")
    parser.add_argument("--gru-trials", type=int, default=12, help="Optuna trials for the GRU.")
    parser.add_argument("--families", nargs="*", help="Families to tune (default: best three from step 6).")
    args = parser.parse_args()
    data = Data()
    results = json.loads(RESULTS.read_text()) if RESULTS.exists() else {}
    results["protocol"] = {"seed": SEED, "gap_hours": GAP // HOUR, "metric": "mean MAE over folds",
                           **data.summary()}
    print(json.dumps(results["protocol"], indent=2))
    for name in args.steps or STEPS:
        step = {**STEPS, **FINAL}[name]
        print(f"\n== {name}: {step.__doc__}", flush=True)
        step(data, results, args)
        save(results)
