import numpy as np

from open_meteo import FEATURES

MODELS = ("random_forest", "linear_regression", "gradient_boosting", "tuned_random_forest", "lightgbm",
          "boosted_ensemble")
# The tuned models from experiments.py use the first 28 CHANGE_FEATURES, the ensemble all of them.
# These all predict the one-hour change. The others see FEATURES and predict the level.
TUNED_INPUTS = 28
CHANGE_INPUTS = {"gradient_boosting": TUNED_INPUTS, "tuned_random_forest": TUNED_INPUTS, "lightgbm": TUNED_INPUTS,
                 "boosted_ensemble": None}
CHANGE_MODELS = tuple(CHANGE_INPUTS)
# Saved in its own file: it needs a system library (OpenMP) that some hosts lack.
OPTIONAL_MODELS = ("lightgbm",)


def model_inputs(name, inputs):
    return inputs[:, :CHANGE_INPUTS[name]] if name in CHANGE_INPUTS else inputs[:, :len(FEATURES)]


def predict(name, model, inputs):
    """PM2.5 one hour ahead. `inputs` rows start with FEATURES, whose first column is the current PM2.5."""
    inputs = np.asarray(inputs, dtype=float)
    predicted = model.predict(model_inputs(name, inputs))
    return np.maximum(0, predicted + inputs[:, 0] if name in CHANGE_INPUTS else predicted)
