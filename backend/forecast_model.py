import numpy as np


class ChangeModel:
    """Predicts next-hour PM2.5 as the current value plus a learned one-hour change.

    The first input column must be the current PM2.5. The wrapped estimator is
    trained on the change, which cross-validation showed works better for tree
    models than predicting the level directly.
    """

    def __init__(self, estimator):
        self.estimator = estimator

    def fit(self, inputs, targets):
        inputs = np.asarray(inputs)
        self.estimator.fit(inputs, np.asarray(targets) - inputs[:, 0])
        return self

    def predict(self, inputs):
        inputs = np.asarray(inputs)
        return inputs[:, 0] + self.estimator.predict(inputs)
