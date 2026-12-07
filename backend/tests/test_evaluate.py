import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from evaluate import build_report, detection_metrics, load_validation_mae, read_data, regression_metrics


class EvaluationTests(unittest.TestCase):
    def test_regression_metrics_match_report_definitions(self):
        metrics = regression_metrics(np.array([10.0, 20.0]), np.array([12.0, 16.0]))
        self.assertAlmostEqual(metrics["mae"], 3.0)
        self.assertAlmostEqual(metrics["mse"], 10.0)
        self.assertAlmostEqual(metrics["rmse"], 10**0.5)
        self.assertEqual(set(metrics), {"mae", "rmse", "mse"})

    def test_detection_metrics_include_counts_precision_recall_and_f1(self):
        metrics = detection_metrics(
            np.array([True, True, False, False]), np.array([True, False, True, False])
        )
        self.assertEqual(metrics["events"], 2)
        self.assertEqual(metrics["warnings"], 2)
        self.assertEqual(metrics["true_positives"], 1)
        self.assertAlmostEqual(metrics["recall"], 0.5)
        self.assertAlmostEqual(metrics["precision"], 0.5)
        self.assertAlmostEqual(metrics["f1"], 0.5)

    def test_report_reproduces_accuracy_warnings_and_grouped_bias(self):
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / "held-out.csv"
            source.write_text(
                "target_epoch,cams_pm25,persistence,model\n"
                "0,30,10,28\n3600,12,10,25\n7200,100,80,90\n10800,70,80,85\n"
            )
            report = build_report(read_data(source), source, {"model": 4.5, "persistence": 8.0})

            self.assertEqual(report["dataset"]["rows"], 4)
            self.assertEqual(report["models"], ["model"])
            self.assertEqual(report["accuracy"]["model"]["validation_mae"], 4.5)
            self.assertGreater(report["accuracy"]["model"]["mae_reduction_vs_persistence_percent"], 0)
            rise = report["warnings"]["model"]["sharp_rise"]
            self.assertAlmostEqual(rise["recall"], 0.5)
            self.assertAlmostEqual(rise["precision"], 0.5)
            high = report["warnings"]["model"]["high_pollution"]
            self.assertAlmostEqual(high["recall"], 1.0)
            self.assertAlmostEqual(high["precision"], 0.5)
            levels = report["error_patterns"]["by_pollution_level"]
            self.assertAlmostEqual(levels[0]["models"]["model"]["bias"], 5.5)

    def test_validation_metrics_choose_best_trial_per_model(self):
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / "metrics.json"
            source.write_text(json.dumps({
                "persistence": {"validation": {"mae": 10}},
                "trials": [
                    {"model": "forest", "validation": {"mae": 8}},
                    {"model": "forest", "validation": {"mae": 7}},
                    {"model": "linear", "validation": {"mae": 9}},
                ],
            }))
            self.assertEqual(load_validation_mae(source), {"persistence": 10.0, "forest": 7.0, "linear": 9.0})

    def test_input_requires_complete_ordered_numeric_columns(self):
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / "held-out.csv"
            source.write_text("target_epoch,cams_pm25,persistence,model\n2,10,9,10\n1,11,10,11\n")
            with self.assertRaisesRegex(ValueError, "strictly increasing"):
                read_data(source)


if __name__ == "__main__":
    unittest.main()
