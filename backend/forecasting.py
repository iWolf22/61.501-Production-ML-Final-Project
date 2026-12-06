import numpy as np

from open_meteo import FEATURES

MODELS = ("random_forest", "linear_regression", "gradient_boosting", "boosted_ensemble")
# Models listed here use that many of the first CHANGE_FEATURES (None means all) and predict the one-hour change.
# The others see FEATURES and predict the level.
CHANGE_INPUTS = {"linear_regression": 28, "gradient_boosting": 28, "boosted_ensemble": None}
CHANGE_MODELS = tuple(CHANGE_INPUTS)


def model_inputs(name, inputs):
    return inputs[:, :CHANGE_INPUTS[name]] if name in CHANGE_INPUTS else inputs[:, :len(FEATURES)]


def predict(name, model, inputs):
    """PM2.5 one hour ahead. `inputs` rows start with FEATURES, whose first column is the current PM2.5."""
    inputs = np.asarray(inputs, dtype=float)
    predicted = model.predict(model_inputs(name, inputs))
    return np.maximum(0, predicted + inputs[:, 0] if name in CHANGE_INPUTS else predicted)
