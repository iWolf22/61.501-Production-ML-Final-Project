from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

evaluation = Path(__file__).resolve().parent / "evaluation"
data = np.genfromtxt(evaluation / "held-out.csv", delimiter=",", names=True)
beijing = ZoneInfo("Asia/Shanghai")
times = [datetime.fromtimestamp(value, tz=beijing) for value in data["target_epoch"]]
figure, axes = plt.subplots(2, 1, figsize=(11, 7), height_ratios=(2, 1), layout="constrained")
axes[0].plot(times, data["cams_pm25"], label="CAMS reference", color="#263a44", linewidth=1)
models = (("random_forest", "Random forest"), ("linear_regression", "Linear regression"),
          ("gradient_boosting", "Gradient boosting"),
          ("tuned_random_forest", "Tuned random forest"), ("lightgbm", "LightGBM"),
          ("boosted_ensemble", "Boosted ensemble"))
for column, label in models:
    axes[0].plot(times, data[column], label=label, linewidth=0.9)
axes[0].set(title="Held-out Beijing PM2.5", ylabel="PM2.5 (µg/m³)")
axes[0].legend()
for column, name in (*models, ("persistence", "Persistence")):
    axes[1].hist(np.abs(data[column] - data["cams_pm25"]), bins=50,
                 histtype="step", label=name)
axes[1].set(xlabel="Absolute error (µg/m³)", ylabel="Hours", yscale="log")
axes[1].legend()
figure.savefig(evaluation / "held-out.png", dpi=160)
