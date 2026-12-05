import json
import unittest
from datetime import UTC, datetime
from unittest.mock import patch

import numpy as np
import requests

from app import MODELS, app
from open_meteo import CHANGE_FEATURES, HOUR, change_features, features
from report import breakdown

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
            patch("app.artifact", return_value=({name: OffsetModel(i) for i, name in enumerate(MODELS)}, "test", {})),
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
        forest, linear, *_, ensemble = (response.json["predictions"][name] for name in MODELS)
        self.assertEqual([row["target_time"] for row in forest], dates)
        self.assertEqual([row["target_time"] for row in linear], dates)
        self.assertEqual(forest[0]["predicted_pm25"], 60)
        self.assertEqual(linear[0]["predicted_pm25"], 61)
        # The change model adds the current PM2.5 to its prediction: (60 + 2) + 60.
        self.assertEqual(ensemble[0]["predicted_pm25"], 60 + 5 + 60)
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
            patch("app.artifact", return_value=({}, "test", {})),
            patch("app.recent_air", return_value=self.air),
            patch("app.recent_weather", unavailable_weather),
        ):
            result = self.client.post("/inference", json={"dates": [iso(CURRENT - HOUR)], "models": list(MODELS)})
        self.assertEqual(result.status_code, 200)
        row = result.json["predictions"]["linear_regression"][0]
        self.assertIsNone(row["predicted_pm25"])
        self.assertEqual(row["reference_pm25"], 59)

    def test_change_features_add_differences_clock_and_next_weather(self):
        values = dict(zip(CHANGE_FEATURES, change_features(self.air, self.weather, CURRENT), strict=True))
        self.assertEqual([values[name] for name in CHANGE_FEATURES[:16]], features(self.air, self.weather, CURRENT))
        self.assertEqual((values["pm2_5_diff_1h"], values["pm2_5_diff_3h"], values["pm2_5_diff_prev"]), (1, 3, 1))
        self.assertEqual(values["pm25_share_of_pm10"], 60 / 2)
        self.assertEqual(values["pm25_minus_mean_24h"], 60 - 48.5)
        self.assertEqual(values["humidity_gap"], 6 - 8)
        # 16:00 UTC on Tuesday 1 December 2026 is midnight on Wednesday in Beijing, day 336 of the year.
        np.testing.assert_allclose(
            [values[name] for name in ("hour_sin", "hour_cos", "dow_sin", "doy_sin")],
            [0, 1, np.sin(4 * np.pi / 7), np.sin(2 * np.pi * 336 / 365.25)], atol=1e-12)
        # No forecast for the next hour yet, so the current weather stands in.
        self.assertEqual(values["temperature_2m_next"], 6)
        self.weather[CURRENT + HOUR] = (20, 7, 8, 9, 90, 12)
        values = dict(zip(CHANGE_FEATURES, change_features(self.air, self.weather, CURRENT)))
        self.assertEqual(values["temperature_2m_next"], 20)
        self.assertAlmostEqual(values["wind_u_next"], -12)

    def test_evaluation_report_is_served_or_reported_unavailable(self):
        report = {key: 1 for key in (
            "model_id", "seed", "split_rows", "split_boundaries_utc", "data_coverage", "trials", "test",
            "persistence", "evaluation", "research")}
        with patch("app.artifact"), patch("app.Path.read_text", return_value=json.dumps({**report, "extra": 2})):
            self.assertEqual(self.client.get("/evaluation").json, report)
        with patch("app.artifact", side_effect=OSError()):
            self.assertEqual(self.client.get("/evaluation").status_code, 503)

    def test_breakdown_counts_sharp_rises(self):
        times = np.array([CURRENT, CURRENT + HOUR])
        result = breakdown(times, np.array([40.0, 100.0]), np.array([40.0, 50.0]), {"model": np.array([60.0, 90.0])})
        self.assertEqual(result["spike_hours"], 1)
        self.assertEqual(result["spikes"]["model"], {"recall": 1.0, "precision": 0.5, "f1": 2 / 3})
        self.assertEqual(result["high"]["model"], {"recall": 1.0, "precision": 1.0, "f1": 1.0})
        self.assertEqual([row["mae"]["model"] for row in result["by_level"]], [20.0, 10.0])

    def test_missing_optional_model_leaves_the_others_working(self):
        models = {name: OffsetModel(0) for name in MODELS if name != "lightgbm"}
        with (
            patch("app.hour_start", return_value=CURRENT),
            patch("app.artifact", return_value=(models, "test", {})),
            patch("app.recent_air", return_value=self.air),
            patch("app.recent_weather", return_value=self.weather),
        ):
            result = self.client.post("/inference", json={"dates": [iso(CURRENT)], "models": list(MODELS)})
        self.assertIsNone(result.json["predictions"]["lightgbm"][0]["predicted_pm25"])
        self.assertIsNotNone(result.json["predictions"]["gradient_boosting"][0]["predicted_pm25"])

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
