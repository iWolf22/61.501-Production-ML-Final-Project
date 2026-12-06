"""Evaluate a trained model's predictions on the held-out test set."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


ROOT = Path(__file__).resolve().parent
GENERATED_INPUT = ROOT / "evaluation" / "held-out.csv"
CHECKED_IN_INPUT = ROOT / "results" / "held-out-predictions.csv"
RESERVED_COLUMNS = {"target_epoch", "cams_pm25", "persistence"}


def default_input():
    """Prefer predictions from the current training run, otherwise use checked-in experiment predictions."""
    return GENERATED_INPUT if GENERATED_INPUT.is_file() else CHECKED_IN_INPUT


def read_data(input_path):
    if not input_path.is_file():
        raise ValueError(f"Evaluation data does not exist: {input_path}")
    try:
        data = np.genfromtxt(input_path, delimiter=",", names=True, encoding="utf-8")
    except (OSError, ValueError) as error:
        raise ValueError(f"Could not read evaluation data: {error}") from error
    if data.dtype.names is None:
        raise ValueError("Evaluation data must have a CSV header")
    return data


def available_models(data):
    return sorted(set(data.dtype.names or ()) - RESERVED_COLUMNS)


def load_column(data, name):
    if data.dtype.names is None or name not in data.dtype.names:
        available = ", ".join(data.dtype.names or ())
        raise ValueError(f"Column {name!r} is missing (available: {available})")
    values = np.atleast_1d(np.asarray(data[name], dtype=float))
    if values.size == 0 or not np.all(np.isfinite(values)):
        raise ValueError(f"Column {name!r} must contain finite numeric values")
    return values


def regression_metrics(actual, predicted):
    errors = predicted - actual
    absolute = np.abs(errors)
    mse = mean_squared_error(actual, predicted)
    return {
        "mae": float(mean_absolute_error(actual, predicted)),
        "rmse": float(np.sqrt(mse)),
        "mse": float(mse),
        "r2": float(r2_score(actual, predicted)),
        "bias": float(np.mean(errors)),
        "median_absolute_error": float(np.median(absolute)),
        "p90_absolute_error": float(np.percentile(absolute, 90)),
        "max_absolute_error": float(np.max(absolute)),
    }


def bootstrap_interval(actual, predicted, metric, samples, seed):
    if samples == 0:
        return None
    generator = np.random.default_rng(seed)
    estimates = np.empty(samples)
    for index in range(samples):
        rows = generator.integers(0, actual.size, actual.size)
        estimates[index] = metric(actual[rows], predicted[rows])
    low, high = np.percentile(estimates, (2.5, 97.5))
    return {"low": float(low), "high": float(high), "confidence": 0.95}


def evaluate(actual, predicted, baseline=None, bootstrap_samples=2000, seed=21):
    actual = np.asarray(actual, dtype=float)
    predicted = np.asarray(predicted, dtype=float)
    if actual.ndim != 1 or predicted.ndim != 1 or actual.size != predicted.size or actual.size < 2:
        raise ValueError("Actual and predicted values must be equal-length one-dimensional arrays with at least two rows")
    if not np.all(np.isfinite(actual)) or not np.all(np.isfinite(predicted)):
        raise ValueError("Actual and predicted values must be finite")
    if bootstrap_samples < 0:
        raise ValueError("Bootstrap samples cannot be negative")

    result = regression_metrics(actual, predicted)
    result["confidence_intervals"] = {
        "mae": bootstrap_interval(
            actual, predicted, lambda y, p: mean_absolute_error(y, p), bootstrap_samples, seed
        ),
        "rmse": bootstrap_interval(
            actual,
            predicted,
            lambda y, p: np.sqrt(mean_squared_error(y, p)),
            bootstrap_samples,
            seed + 1,
        ),
    }

    baseline_result = None
    if baseline is not None:
        baseline = np.asarray(baseline, dtype=float)
        if baseline.shape != actual.shape or not np.all(np.isfinite(baseline)):
            raise ValueError("Baseline values must be finite and have the same shape as actual values")
        baseline_result = regression_metrics(actual, baseline)
        result["improvement_over_baseline_percent"] = {
            metric: float(100 * (baseline_result[metric] - result[metric]) / baseline_result[metric])
            if baseline_result[metric] != 0 else None
            for metric in ("mae", "rmse", "mse")
        }
    return result, baseline_result


def evaluate_file(input_path, model, bootstrap_samples=2000, seed=21, data=None):
    input_path = Path(input_path)
    data = read_data(input_path) if data is None else data
    names = set(data.dtype.names or ())
    models = available_models(data)
    if model not in models:
        choices = ", ".join(models) or "none"
        raise ValueError(f"Unknown model {model!r}; available models: {choices}")

    actual = load_column(data, "cams_pm25")
    predicted = load_column(data, model)
    baseline = load_column(data, "persistence") if "persistence" in names else None
    if predicted.shape != actual.shape:
        raise ValueError("Target and prediction columns have different lengths")
    metrics, baseline_metrics = evaluate(actual, predicted, baseline, bootstrap_samples, seed)
    summary = {
        "model": model,
        "dataset": {
            "path": str(input_path),
            "sha256": hashlib.sha256(input_path.read_bytes()).hexdigest(),
            "rows": int(actual.size),
            "target": "cams_pm25",
        },
        "metrics": metrics,
    }
    if baseline_metrics is not None:
        summary["baseline"] = {"name": "persistence", "metrics": baseline_metrics}
    return summary


def print_summary(summary):
    metrics = summary["metrics"]
    print(f"Model: {summary['model']} ({summary['dataset']['rows']} held-out rows)")
    print(f"MAE: {metrics['mae']:.3f} | RMSE: {metrics['rmse']:.3f} | R²: {metrics['r2']:.3f} | Bias: {metrics['bias']:.3f}")
    improvement = metrics.get("improvement_over_baseline_percent")
    if improvement:
        print(f"MAE improvement over persistence: {improvement['mae']:.2f}%")


def main():
    parser = argparse.ArgumentParser(description="Evaluate models on saved held-out predictions.")
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument("--model", help="One prediction column to evaluate")
    selection.add_argument("--all", action="store_true", help="Evaluate every model column in the input")
    parser.add_argument("--list-models", action="store_true", help="List available prediction columns and exit")
    parser.add_argument("--input", type=Path, default=default_input(), help="Held-out prediction CSV")
    parser.add_argument("--output", type=Path, help="Summary JSON; only valid with --model")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "evaluation",
                        help="Directory for default and --all summary files")
    parser.add_argument("--bootstrap-samples", type=int, default=2000, help="Resamples for 95%% confidence intervals; 0 disables")
    parser.add_argument("--seed", type=int, default=21, help="Bootstrap random seed")
    args = parser.parse_args()
    try:
        data = read_data(args.input)
    except ValueError as error:
        parser.error(str(error))
    models = available_models(data)
    if args.list_models:
        print("\n".join(models))
        return
    if not args.model and not args.all:
        parser.error("one of --model, --all, or --list-models is required")
    if args.output and args.all:
        parser.error("--output can only be used with --model; use --output-dir with --all")

    selected = models if args.all else [args.model]
    for model in selected:
        try:
            summary = evaluate_file(args.input, model, args.bootstrap_samples, args.seed, data=data)
        except ValueError as error:
            parser.error(str(error))
        output = args.output if args.output else args.output_dir / f"{model}-summary.json"
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(summary, indent=2) + "\n")
        print_summary(summary)
        print(f"Summary written to {output}")


if __name__ == "__main__":
    main()
