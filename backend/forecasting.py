import numpy as np

from open_meteo import FEATURES

MODELS = ("random_forest", "linear_regression", "gradient_boosting")
# These models see all of CHANGE_FEATURES and predict the one-hour change. The others see FEATURES and predict the level.
CHANGE_MODELS = ("gradient_boosting",)


def predict(name, model, inputs):
    """PM2.5 one hour ahead. `inputs` rows start with FEATURES, whose first column is the current PM2.5."""
    inputs = np.asarray(inputs, dtype=float)
    if name in CHANGE_MODELS:
        return np.maximum(0, model.predict(inputs) + inputs[:, 0])
    return np.maximum(0, model.predict(inputs[:, :len(FEATURES)]))
