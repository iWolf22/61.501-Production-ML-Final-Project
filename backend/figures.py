"""Draw the report figures from the last training run. Run train.py first.

    python figures.py            # writes ../docs/figures/*.png
"""
import base64
import json
from datetime import datetime
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt

from report import BEIJING, HIGH, SPIKE

ROOT = Path(__file__).resolve().parent
OUT = ROOT.parent / "docs" / "figures"
# Same colours as the dashboard.
SERIES = {
    "boosted_ensemble": ("Boosted ensemble", "#2a6fdb"),
    "gradient_boosting": ("Gradient boosting", "#b4541e"),
    "random_forest": ("Random forest", "#008a73"),
    "linear_regression": ("Linear regression", "#7352a3"),
    "persistence": ("No change", "#8a9a95"),
}
UNIT = "µg/m³"
# Notebook outputs reused in the report, so they can be traced to the cell that drew them.
NOTEBOOK_FIGURES = {
    "eda_feature_engineering": {11: "eda-series", 12: "eda-distribution", 14: "eda-season-daily",
                                20: "eda-correlation", 23: "eda-wind", 25: "eda-autocorrelation",
                                30: "eda-feature-relevance", 32: "eda-pca-vif"},
    "model_training": {10: "model-dimensions", 13: "model-pca"},
}


def save(figure, name):
    figure.savefig(OUT / f"{name}.png", dpi=150)
    plt.close(figure)


def notebook_figures():
    for notebook, cells in NOTEBOOK_FIGURES.items():
        content = json.loads((ROOT.parent / "notebooks" / f"{notebook}.ipynb").read_text(encoding="utf-8"))["cells"]
        for index, name in cells.items():
            image = next(o["data"]["image/png"] for o in content[index]["outputs"] if "image/png" in o.get("data", {}))
            (OUT / f"{name}.png").write_bytes(base64.b64decode(image))


def accuracy(report):
    scores = {**report["test"], "persistence": report["persistence"]["test"]}
    figure, axes = plt.subplots(1, 2, figsize=(11, 3.4), layout="constrained", sharey=True)
    labels = [SERIES[key][0] for key in SERIES]
    for axis, metric in zip(axes, ("mae", "rmse")):
        bars = axis.barh(labels, [scores[key][metric] for key in SERIES], color=[c for _, c in SERIES.values()],
                         height=0.65)
        axis.bar_label(bars, fmt="%.2f", padding=3, fontsize=9)
        axis.set(title=f"Held-out {metric.upper()} ({UNIT}), lower is better", xlim=(0, 22 if metric == "rmse" else 13.5))
        axis.grid(axis="y", visible=False)
    axes[0].invert_yaxis()
    save(figure, "heldout-accuracy")


def lines(axis, x, rows, key, names=SERIES):
    for name in names:
        label, colour = SERIES[name]
        axis.plot(x, [row[key][name] for row in rows], label=label, color=colour, linewidth=2, marker="o", markersize=4)


def by_month_and_level(evaluation):
    months = evaluation["by_month"]
    figure, axis = plt.subplots(figsize=(11, 3.6), layout="constrained")
    lines(axis, [datetime.strptime(r["month"], "%Y-%m").strftime("%b %y") for r in months], months, "mae")
    axis.set(title="Held-out error by month", ylabel=f"MAE ({UNIT})", ylim=(0, None))
    axis.legend(ncols=5, fontsize=9, loc="upper center")
    axis.set_ylim(0, 25)
    save(figure, "heldout-by-month")

    levels = evaluation["by_level"]
    figure, axes = plt.subplots(1, 2, figsize=(11, 3.8), layout="constrained")
    positions = np.arange(len(levels))
    ticks = [f"{r['level']}\n{r['hours']:,} h" for r in levels]
    for axis, key in zip(axes, ("mae", "bias")):
        for offset, (name, (label, colour)) in enumerate(SERIES.items()):
            axis.bar(positions + (offset - 2) * 0.16, [r[key][name] for r in levels], width=0.14, color=colour,
                     label=label)
        axis.set_xticks(positions, ticks)
        axis.set_xlabel(f"Actual PM2.5 ({UNIT})")
        axis.grid(axis="x", visible=False)
    axes[0].set(title=f"Size of error: MAE ({UNIT})")
    axes[0].legend(fontsize=9)
    axes[1].set(title=f"Direction of error: forecast minus actual ({UNIT})")
    axes[1].axhline(0, color="#333333", linewidth=0.8)
    save(figure, "bias-by-level")


def by_hour(evaluation):
    rows = evaluation["by_hour"]
    hours = [r["hour"] for r in rows]
    figure, axes = plt.subplots(1, 2, figsize=(11, 3.6), layout="constrained")
    lines(axes[0], hours, rows, "mae")
    lines(axes[1], hours, rows, "bias")
    axes[0].set(title=f"MAE by hour of day ({UNIT})", xlabel="Beijing hour", ylim=(0, None))
    axes[1].set(title=f"Bias by hour of day ({UNIT})", xlabel="Beijing hour")
    axes[1].axhline(0, color="#333333", linewidth=0.8)
    figure.legend(*axes[0].get_legend_handles_labels(), ncols=5, fontsize=9, loc="outside lower center")
    save(figure, "bias-by-hour")


def precision_recall(evaluation):
    curves = evaluation["curves"]
    figure, axes = plt.subplots(1, 2, figsize=(11, 4.2), layout="constrained")
    titles = {"rises": f"Sharp rises (+{SPIKE} {UNIT} or more): {evaluation['spike_hours']:,} h",
              "high": f"High-pollution hours ({HIGH} {UNIT} or more): {evaluation['high_hours']:,} h"}
    for axis, (kind, title) in zip(axes, titles.items()):
        for name, (label, colour) in SERIES.items():
            if name in curves[kind]:
                axis.plot(curves["recall"], curves[kind][name], color=colour, linewidth=2, label=label)
        axis.set(title=title, xlabel="Recall (share of events caught)", ylabel="Precision (share of alerts right)")
        axis.legend(fontsize=9, loc="lower left")
    axes[0].set_ylim(0, 1.02)
    axes[1].set_ylim(0.6, 1.01)
    save(figure, "precision-recall")


def importance(evaluation):
    rows = evaluation["importance"]
    figure, axis = plt.subplots(figsize=(10, 3.4), layout="constrained")
    bars = axis.barh([f"{r['group']} ({r['inputs']})" for r in rows], [r["mae_increase"] for r in rows],
                     color=SERIES["boosted_ensemble"][1], height=0.65)
    axis.bar_label(bars, fmt="+%.2f", padding=3, fontsize=9)
    axis.invert_yaxis()
    axis.grid(axis="y", visible=False)
    axis.set(title="Boosted ensemble: rise in held-out MAE when a group of inputs is shuffled",
             xlabel=f"Increase in MAE ({UNIT})", xlim=(0, max(r["mae_increase"] for r in rows) * 1.15))
    save(figure, "importance")


def predictions():
    data = np.genfromtxt(ROOT / "evaluation" / "held-out.csv", delimiter=",", names=True)
    actual, predicted = data["cams_pm25"], data["boosted_ensemble"]
    times = np.array([datetime.fromtimestamp(t, BEIJING).replace(tzinfo=None) for t in data["target_epoch"]])
    figure, axes = plt.subplots(1, 2, figsize=(11, 4), layout="constrained", width_ratios=(1, 1.7))
    limit = float(max(actual.max(), predicted.max()))
    cells = axes[0].hexbin(actual, predicted, gridsize=45, bins="log", mincnt=1, cmap="Blues")
    axes[0].plot((0, limit), (0, limit), color="#333333", linewidth=0.8, linestyle="--")
    axes[0].set(title="Boosted ensemble: forecast against actual", xlabel=f"CAMS PM2.5 ({UNIT})",
                ylabel=f"Forecast ({UNIT})")
    figure.colorbar(cells, ax=axes[0], label="Hours (log)")
    # The week around the highest held-out hour shows how the forecast behaves in an episode.
    peak = times[np.argmax(actual)]
    window = np.abs(np.array([(t - peak).total_seconds() for t in times])) <= 3.5 * 86400
    axes[1].plot(times[window], actual[window], color="#263a44", linewidth=2, label="CAMS reference")
    for name in ("boosted_ensemble", "random_forest", "persistence"):
        label, colour = SERIES[name]
        axes[1].plot(times[window], data[name][window], color=colour, linewidth=1.3, label=label)
    axes[1].set(title=f"Week around the highest held-out hour ({peak:%d %b %Y})", ylabel=f"PM2.5 ({UNIT})")
    axes[1].xaxis.set_major_formatter(mdates.DateFormatter("%d %b"))
    axes[1].legend(fontsize=9)
    save(figure, "forecast-vs-actual")


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"axes.grid": True, "grid.color": "#e6e9e8", "axes.axisbelow": True,
                         "axes.spines.top": False, "axes.spines.right": False, "axes.titlesize": 11,
                         "axes.titlelocation": "left"})
    report = json.loads((ROOT / "artifacts" / "metrics.json").read_text())
    notebook_figures()
    accuracy(report)
    by_month_and_level(report["evaluation"])
    by_hour(report["evaluation"])
    precision_recall(report["evaluation"])
    importance(report["evaluation"])
    predictions()
    print(f"Figures written to {OUT}")


if __name__ == "__main__":
    main()
