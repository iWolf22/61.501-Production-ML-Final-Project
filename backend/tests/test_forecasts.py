import unittest
from datetime import UTC, datetime
from unittest.mock import patch

import numpy as np
import requests

from app import MODELS, app
from open_meteo import HOUR, features

CURRENT = int(datetime(2026, 12, 1, 16, tzinfo=UTC).timestamp())


def iso(hour):
    return datetime.fromtimestamp(hour, UTC).isoformat()


class OffsetModel:
    def __init__(self, offset):
        self.offset = offset

    def predict(self, inputs):
        return np.asarray(inputs)[:, 0] + self.offset


class InferenceTests(unittest.TestCase):
    def setUp(self):
        self.client = app.test_client()
        self.air = {CURRENT + n * HOUR: (60 + n, 1, 2, 3, 4, 5) for n in range(-49, 2)}
        self.weather = {CURRENT + n * HOUR: (6, 7, 8, 9, 10, 11) for n in range(-25, 1)}

    def post(self, dates):
        with (
            patch("app.hour_start", return_value=CURRENT),
            patch("app.artifact", return_value=({name: OffsetModel(i) for i, name in enumerate(MODELS)}, "test")),
            patch("app.recent_air", return_value=self.air) as air,
            patch("app.recent_weather", return_value=self.weather) as weather,
        ):
            result = self.client.post("/inference", json={"dates": dates, "models": list(MODELS)})
        air.assert_called_once_with()
        weather.assert_called_once_with()
        return result

    def test_full_batch_uses_previous_hour_and_preserves_request_order(self):
        targets = [CURRENT + HOUR, *(CURRENT - n * HOUR for n in range(24, 0, -1))]
        dates = [iso(target) for target in targets]
        response = self.post(dates)
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json["model_version"], "test")
        forest, linear = (response.json["predictions"][name] for name in MODELS)
        self.assertEqual([row["target_time"] for row in forest], dates)
        self.assertEqual([row["target_time"] for row in linear], dates)
        self.assertEqual(forest[0]["predicted_pm25"], 60)
        self.assertEqual(linear[0]["predicted_pm25"], 61)
        self.assertIsNone(forest[0]["reference_pm25"])
        self.assertEqual(forest[1]["predicted_pm25"], 35)
        self.assertEqual(forest[1]["reference_pm25"], 36)
        self.assertTrue(all(row["predicted_pm25"] is not None for row in forest))

    def test_missing_lag_preserves_reference_and_other_predictions(self):
        del self.air[CURRENT - 49 * HOUR]
        dates = [iso(CURRENT - 24 * HOUR), iso(CURRENT + HOUR)]
        forest = self.post(dates).json["predictions"]["random_forest"]
        self.assertIsNone(forest[0]["predicted_pm25"])
        self.assertEqual(forest[0]["reference_pm25"], 36)
        self.assertEqual(forest[1]["predicted_pm25"], 60)

    def test_weather_failure_keeps_available_cams_reference(self):
        def unavailable_weather():
            raise requests.Timeout()

        with (
            patch("app.hour_start", return_value=CURRENT),
            patch("app.artifact", return_value=({}, "test")),
            patch("app.recent_air", return_value=self.air),
            patch("app.recent_weather", unavailable_weather),
        ):
            result = self.client.post("/inference", json={"dates": [iso(CURRENT - HOUR)], "models": list(MODELS)})
        self.assertEqual(result.status_code, 200)
        row = result.json["predictions"]["linear_regression"][0]
        self.assertIsNone(row["predicted_pm25"])
        self.assertEqual(row["reference_pm25"], 59)

    def test_invalid_requests(self):
        for dates, names in (
            (["2026-12-01T16:00:00"], list(MODELS)),
            (["2026-12-01T16:30:00Z"], list(MODELS)),
            ([iso(CURRENT)], ["unknown"]),
            ([iso(CURRENT)] * 26, list(MODELS)),
        ):
            with self.subTest(dates=dates, models=names):
                self.assertEqual(self.client.post("/inference", json={"dates": dates, "models": names}).status_code, 400)

    def test_shared_features_use_exact_lags(self):
        values = features(self.air, self.weather, CURRENT)
        self.assertEqual(values[-4:], [59, 57, 36, 48.5])
        del self.air[CURRENT - 2 * HOUR]
        self.assertIsNone(features(self.air, self.weather, CURRENT))
