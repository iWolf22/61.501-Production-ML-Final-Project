"""Reproduce the report's held-out evaluation tables and figures."""

import argparse
import csv
import hashlib
import json
import os
import tempfile
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
from sklearn.metrics import precision_recall_curve


ROOT = Path(__file__).resolve().parent
INPUT_CANDIDATES = (
    ROOT / "evaluation" / "held-out.csv",
    ROOT / "evaluation" / "evaluation" / "held-out.csv",
    ROOT / "results" / "held-out-predictions.csv",
)
DEFAULT_METRICS = ROOT / "artifacts" / "metrics.json"
RESERVED_COLUMNS = {"target_epoch", "cams_pm25", "persistence"}
MODEL_ORDER = ("boosted_ensemble", "gradient_boosting", "random_forest", "linear_regression")
LABELS = {
    "boosted_ensemble": "Boosted ensemble", "gradient_boosting": "Gradient boosting",
    "random_forest": "Random forest", "linear_regression": "Linear regression", "persistence": "Persistence",
}
COLORS = {
    "boosted_ensemble": "#2a6fdb", "gradient_boosting": "#b4541e", "random_forest": "#008a73",
    "linear_regression": "#7352a3", "persistence": "#8c9a96",
}
LEVELS = (("0-35", 0, 35), ("35-75", 35, 75), ("75-150", 75, 150), ("150+", 150, np.inf))
RISE_THRESHOLD = 15
HIGH_THRESHOLD = 75
BEIJING = ZoneInfo("Asia/Shanghai")


def pyplot():
    """Load the plotting dependency only for report generation, not API test runs."""
    cache = Path(tempfile.gettempdir()) / "beijing-air-matplotlib"
    os.environ.setdefault("MPLCONFIGDIR", str(cache))
    os.environ.setdefault("XDG_CACHE_HOME", str(cache))
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    return plt


def default_input():
    return next((path for path in INPUT_CANDIDATES if path.is_file()), INPUT_CANDIDATES[0])


def read_data(path):
    path = Path(path)
    if not path.is_file():
        raise ValueError(f"Evaluation data does not exist: {path}")
    try:
        data = np.atleast_1d(np.genfromtxt(path, delimiter=",", names=True, encoding="utf-8"))
    except (OSError, ValueError) as error:
        raise ValueError(f"Could not read evaluation data: {error}") from error
    names = data.dtype.names or ()
    missing = RESERVED_COLUMNS - set(names)
    if missing:
        raise ValueError(f"Evaluation data is missing columns: {', '.join(sorted(missing))}")
    if len(data) < 2:
        raise ValueError("Evaluation data must contain at least two rows")
    for name in names:
        if not np.all(np.isfinite(np.asarray(data[name], dtype=float))):
            raise ValueError(f"Column {name!r} must contain only finite numeric values")
    times = np.asarray(data["target_epoch"], dtype=float)
    if len(np.unique(times)) != len(times) or not np.all(np.diff(times) > 0):
        raise ValueError("target_epoch must contain unique, strictly increasing timestamps")
    return data


def available_models(data):
    names = set(data.dtype.names or ()) - RESERVED_COLUMNS
    return [*filter(names.__contains__, MODEL_ORDER), *sorted(names - set(MODEL_ORDER))]


def series(data, models):
    return {name: np.asarray(data[name], dtype=float) for name in (*models, "persistence")}


def regression_metrics(actual, predicted):
    error = predicted - actual
    mse = float(np.mean(error**2))
    return {"mae": float(np.mean(np.abs(error))), "rmse": float(np.sqrt(mse)), "mse": mse}


def detection_metrics(actual, flagged):
    actual = np.asarray(actual, dtype=bool)
    flagged = np.asarray(flagged, dtype=bool)
    true_positive = int(np.sum(actual & flagged))
    actual_count = int(np.sum(actual))
    flagged_count = int(np.sum(flagged))
    return {
        "events": actual_count, "warnings": flagged_count, "true_positives": true_positive,
        "recall": true_positive / actual_count if actual_count else None,
        "precision": true_positive / flagged_count if flagged_count else None,
        "f1": 2 * true_positive / (actual_count + flagged_count) if actual_count + flagged_count else None,
    }


def load_validation_mae(path):
    """Read chosen validation scores from train.py's matching metrics report."""
    if path is None or not Path(path).is_file():
        return {}
    try:
        report = json.loads(Path(path).read_text())
        scores = {"persistence": float(report["persistence"]["validation"]["mae"])}
        for trial in report["trials"]:
            name = trial["model"]
            mae = float(trial["validation"]["mae"])
            scores[name] = min(scores.get(name, np.inf), mae)
        return scores
    except (KeyError, TypeError, ValueError, json.JSONDecodeError) as error:
        raise ValueError(f"Invalid training metrics file {path}: {error}") from error


def grouped_errors(actual, predictions, masks, labels):
    rows = []
    for label, mask in zip(labels, masks):
        row = {"group": label, "hours": int(np.sum(mask)), "models": {}}
        for name, predicted in predictions.items():
            error = predicted[mask] - actual[mask]
            row["models"][name] = {
                "mae": float(np.mean(np.abs(error))) if error.size else None,
                "bias": float(np.mean(error)) if error.size else None,
            }
        rows.append(row)
    return rows


def build_report(data, input_path, validation_mae=None):
    models = available_models(data)
    if not models:
        raise ValueError("Evaluation data has no model prediction columns")
    actual = np.asarray(data["cams_pm25"], dtype=float)
    current = np.asarray(data["persistence"], dtype=float)
    predictions = series(data, models)
    validation_mae = validation_mae or {}
    baseline = regression_metrics(actual, current)
    accuracy = {}
    for name, predicted in predictions.items():
        metrics = regression_metrics(actual, predicted)
        metrics["validation_mae"] = validation_mae.get(name)
        metrics["mae_reduction_vs_persistence_percent"] = (
            None if name == "persistence" else 100 * (baseline["mae"] - metrics["mae"]) / baseline["mae"]
        )
        accuracy[name] = metrics

    actual_rise = actual - current >= RISE_THRESHOLD
    actual_high = actual >= HIGH_THRESHOLD
    warnings = {
        name: {
            "sharp_rise": detection_metrics(actual_rise, predicted - current >= RISE_THRESHOLD),
            "high_pollution": detection_metrics(actual_high, predicted >= HIGH_THRESHOLD),
        }
        for name, predicted in predictions.items()
    }
    timestamps = np.asarray(data["target_epoch"], dtype=int)
    dates = np.array([datetime.fromtimestamp(int(value), BEIJING) for value in timestamps])
    months = np.array([date.strftime("%Y-%m") for date in dates])
    hours = np.array([date.hour for date in dates])
    level_masks = [(actual >= low) & (actual < high) for _, low, high in LEVELS]
    unique_months = sorted(set(months))
    return {
        "dataset": {
            "path": str(input_path), "sha256": hashlib.sha256(Path(input_path).read_bytes()).hexdigest(),
            "rows": int(len(actual)),
            "start_utc": datetime.fromtimestamp(int(timestamps[0]), ZoneInfo("UTC")).isoformat(),
            "end_utc": datetime.fromtimestamp(int(timestamps[-1]), ZoneInfo("UTC")).isoformat(),
            "target": "cams_pm25",
        },
        "thresholds": {"sharp_rise_ug_m3": RISE_THRESHOLD, "high_pollution_ug_m3": HIGH_THRESHOLD},
        "models": models, "accuracy": accuracy, "warnings": warnings,
        "error_patterns": {
            "by_pollution_level": grouped_errors(actual, predictions, level_masks, [level[0] for level in LEVELS]),
            "by_month": grouped_errors(actual, predictions, [months == month for month in unique_months], unique_months),
            "by_beijing_hour": grouped_errors(actual, predictions, [hours == hour for hour in range(24)], range(24)),
        },
    }


def write_csv_tables(report, output_dir):
    names = [*report["models"], "persistence"]
    with (output_dir / "table-6-accuracy.csv").open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(("model", "mae", "rmse", "mse", "validation_mae", "mae_reduction_vs_persistence_percent"))
        for name in names:
            metrics = report["accuracy"][name]
            writer.writerow((name, metrics["mae"], metrics["rmse"], metrics["mse"],
                             metrics["validation_mae"], metrics["mae_reduction_vs_persistence_percent"]))
    with (output_dir / "table-7-warning-performance.csv").open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(("model", "rise_recall", "rise_precision", "rise_f1",
                         "high_recall", "high_precision", "high_f1"))
        for name in names:
            rise = report["warnings"][name]["sharp_rise"]
            high = report["warnings"][name]["high_pollution"]
            writer.writerow((name, rise["recall"], rise["precision"], rise["f1"],
                             high["recall"], high["precision"], high["f1"]))


def style(name):
    return {"label": LABELS.get(name, name.replace("_", " ").title()), "color": COLORS.get(name)}


def plot_accuracy(report, output_dir):
    plt = pyplot()
    names = [*report["models"], "persistence"]
    figure, axes = plt.subplots(1, 2, figsize=(10, 4.8), layout="constrained")
    for axis, metric, title in zip(axes, ("mae", "rmse"), ("Held-out MAE", "Held-out RMSE")):
        values = [report["accuracy"][name][metric] for name in names]
        labels = [style(name)["label"] for name in names]
        colors = [style(name)["color"] for name in names]
        bars = axis.barh(labels[::-1], values[::-1], color=colors[::-1])
        axis.bar_label(bars, fmt="%.2f", padding=3, fontsize=8)
        axis.set(title=f"{title} (lower is better)", xlabel="PM2.5 error (µg/m³)")
        axis.spines[["top", "right"]].set_visible(False)
    figure.savefig(output_dir / "accuracy.png", dpi=180)
    plt.close(figure)


def plot_warning_and_bias(data, report, output_dir):
    plt = pyplot()
    models = report["models"]
    names = [*models, "persistence"]
    actual = np.asarray(data["cams_pm25"], dtype=float)
    current = np.asarray(data["persistence"], dtype=float)
    real_rise = actual - current >= RISE_THRESHOLD
    figure, axes = plt.subplots(1, 2, figsize=(11, 4.5), layout="constrained")
    for name in models:
        precision, recall, _ = precision_recall_curve(real_rise, np.asarray(data[name]) - current)
        axes[0].plot(recall, precision, linewidth=1.7, **style(name))
        point = report["warnings"][name]["sharp_rise"]
        axes[0].scatter(point["recall"], point["precision"], color=style(name)["color"], s=22)
    axes[0].set(xlim=(0, 1), ylim=(0, 1.02), xlabel="Recall", ylabel="Precision",
                title=f"Sharp rises (actual increase ≥ {RISE_THRESHOLD} µg/m³)")
    axes[0].legend(fontsize=8)
    axes[0].grid(alpha=0.2)

    levels = report["error_patterns"]["by_pollution_level"]
    x = np.arange(len(levels))
    width = 0.8 / len(names)
    for index, name in enumerate(names):
        values = [row["models"][name]["bias"] for row in levels]
        axes[1].bar(x + (index - (len(names) - 1) / 2) * width, values, width, **style(name))
    axes[1].axhline(0, color="#263a44", linewidth=0.8)
    axes[1].set(xticks=x, xticklabels=[row["group"] for row in levels], xlabel="Actual PM2.5 (µg/m³)",
                ylabel="Mean forecast minus actual (µg/m³)", title="Bias by pollution level")
    axes[1].legend(fontsize=7)
    axes[1].spines[["top", "right"]].set_visible(False)
    figure.savefig(output_dir / "warning-and-bias.png", dpi=180)
    plt.close(figure)


def plot_error_patterns(report, output_dir):
    plt = pyplot()
    names = [*report["models"], "persistence"]
    figure, axes = plt.subplots(1, 2, figsize=(11, 4.5), layout="constrained")
    groups = (("by_month", "Month", "Held-out MAE by month"),
              ("by_beijing_hour", "Target hour in Beijing", "Held-out MAE by hour of day"))
    for axis, (key, xlabel, title) in zip(axes, groups):
        rows = report["error_patterns"][key]
        x = np.arange(len(rows))
        for name in names:
            axis.plot(x, [row["models"][name]["mae"] for row in rows], marker="o", markersize=3,
                      linewidth=1.4, **style(name))
        labels = [str(row["group"])[5:] if key == "by_month" else str(row["group"]) for row in rows]
        axis.set(xticks=x, xticklabels=labels, xlabel=xlabel, ylabel="MAE (µg/m³)", title=title)
        axis.tick_params(axis="x", rotation=45 if key == "by_month" else 0, labelsize=8)
        axis.grid(alpha=0.2)
    axes[0].legend(fontsize=7)
    figure.savefig(output_dir / "error-patterns.png", dpi=180)
    plt.close(figure)


def plot_extreme_event(data, report, output_dir):
    plt = pyplot()
    models = report["models"]
    primary = "boosted_ensemble" if "boosted_ensemble" in models else models[0]
    actual = np.asarray(data["cams_pm25"], dtype=float)
    timestamps = np.asarray(data["target_epoch"], dtype=int)
    dates = np.array([datetime.fromtimestamp(int(value), BEIJING) for value in timestamps])
    figure, axes = plt.subplots(1, 2, figsize=(11, 4.5), layout="constrained")
    maximum = max(float(np.max(actual)), float(np.max(data[primary])))
    image = axes[0].hexbin(actual, data[primary], gridsize=55, bins="log", mincnt=1, cmap="Blues")
    axes[0].plot((0, maximum), (0, maximum), linestyle="--", color="#263a44", linewidth=0.8)
    axes[0].set(xlabel="CAMS PM2.5 (µg/m³)", ylabel="Forecast (µg/m³)",
                title=f"{style(primary)['label']}: forecast against actual")
    figure.colorbar(image, ax=axes[0], label="Hours (log scale)")
    peak = int(np.argmax(actual))
    mask = np.abs(timestamps - timestamps[peak]) <= 3.5 * 24 * 3600
    axes[1].plot(dates[mask], actual[mask], label="CAMS reference", color="#263a44", linewidth=1.3)
    shown = [primary] + (["random_forest"] if "random_forest" in models and primary != "random_forest" else [])
    for name in shown:
        axes[1].plot(dates[mask], data[name][mask], linewidth=1, **style(name))
    axes[1].plot(dates[mask], data["persistence"][mask], linewidth=0.9, **style("persistence"))
    axes[1].set(title="Week around the highest held-out hour", ylabel="PM2.5 (µg/m³)")
    axes[1].tick_params(axis="x", rotation=35, labelsize=8)
    axes[1].legend(fontsize=8)
    figure.savefig(output_dir / "extreme-event.png", dpi=180)
    plt.close(figure)


def print_report(report, validation_available):
    print(f"Held-out evaluation: {report['dataset']['rows']} rows")
    print("Model                 MAE     RMSE      MSE   Val MAE   Reduction")
    for name in (*report["models"], "persistence"):
        metrics = report["accuracy"][name]
        validation = f"{metrics['validation_mae']:.2f}" if metrics["validation_mae"] is not None else "—"
        reduction = (f"{metrics['mae_reduction_vs_persistence_percent']:.0f}%"
                     if metrics["mae_reduction_vs_persistence_percent"] is not None else "—")
        print(f"{style(name)['label']:20s} {metrics['mae']:7.2f} {metrics['rmse']:8.2f} "
              f"{metrics['mse']:8.1f} {validation:>9s} {reduction:>11s}")
    if not validation_available:
        print("Validation MAE omitted: matching artifacts/metrics.json was not provided.")


def main():
    parser = argparse.ArgumentParser(description="Reproduce the report's held-out metrics, tables, and figures.")
    parser.add_argument("--input", type=Path, default=default_input(), help="Held-out prediction CSV")
    parser.add_argument("--metrics", type=Path, default=DEFAULT_METRICS,
                        help="Optional matching training metrics.json, used for validation MAE")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "evaluation" / "report",
                        help="Directory for the JSON summary, CSV tables, and PNG figures")
    args = parser.parse_args()
    try:
        data = read_data(args.input)
        validation = load_validation_mae(args.metrics)
        report = build_report(data, args.input, validation)
    except ValueError as error:
        parser.error(str(error))
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "evaluation-summary.json").write_text(json.dumps(report, indent=2) + "\n")
    write_csv_tables(report, args.output_dir)
    plot_accuracy(report, args.output_dir)
    plot_warning_and_bias(data, report, args.output_dir)
    plot_error_patterns(report, args.output_dir)
    plot_extreme_event(data, report, args.output_dir)
    print_report(report, bool(validation))
    print(f"Report files written to {args.output_dir}")


if __name__ == "__main__":
    main()
