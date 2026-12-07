"""Score the decision tree named in the proposal on the same splits as train.py. Offline only, not served.

    python decision_tree.py      # needs evaluation/archive.json.gz from train.py
"""
import gzip
import json

from sklearn.tree import DecisionTreeRegressor

import train as t
from open_meteo import AIR_UNITS, FEATURES, WEATHER_UNITS, hourly


def main():
    payload = json.loads(gzip.decompress(t.SNAPSHOT.read_bytes()))
    air, weather = hourly(payload["air"], AIR_UNITS), hourly(payload["weather"], WEATHER_UNITS)

    def split(start, end):
        _, inputs, targets = t.examples(air, weather, start, end)
        return inputs[:, :len(FEATURES)], targets

    def fit(depth, inputs, targets):
        return DecisionTreeRegressor(max_depth=depth, random_state=t.SEED).fit(inputs, targets)

    train, validation = split(t.START, t.TRAIN_END), split(t.TRAIN_END, t.VALIDATION_END)
    scores = {depth: t.score(validation[1], fit(depth, *train).predict(validation[0]))
              for depth in (4, 6, 8, 10, 12, 16)}
    depth = min(scores, key=lambda d: scores[d]["mae"])
    test_x, test_y = split(t.VALIDATION_END, t.END)
    model = fit(depth, *split(t.START, t.VALIDATION_END - t.GAP))
    print(json.dumps({"max_depth": depth, "validation": scores[depth],
                      "test": t.score(test_y, model.predict(test_x))}, indent=2))


if __name__ == "__main__":
    main()
