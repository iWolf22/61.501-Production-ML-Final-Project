import tempfile
import unittest
from pathlib import Path

import numpy as np

from evaluate import available_models, evaluate, evaluate_file, read_data


class EvaluationTests(unittest.TestCase):
    def test_metrics_and_baseline_improvement(self):
        actual = np.array([10.0, 20.0, 30.0, 40.0])
        predicted = np.array([12.0, 18.0, 33.0, 37.0])
        baseline = np.array([5.0, 15.0, 25.0, 35.0])

        metrics, baseline_metrics = evaluate(actual, predicted, baseline, bootstrap_samples=0)

        self.assertAlmostEqual(metrics["mae"], 2.5)
        self.assertAlmostEqual(metrics["bias"], 0.0)
        self.assertAlmostEqual(baseline_metrics["mae"], 5.0)
        self.assertAlmostEqual(metrics["improvement_over_baseline_percent"]["mae"], 50.0)
        self.assertIsNone(metrics["confidence_intervals"]["mae"])

    def test_file_selects_requested_model(self):
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / "held-out.csv"
            source.write_text(
                "target_epoch,cams_pm25,persistence,first,second\n"
                "1,10,8,9,20\n"
                "2,20,18,19,30\n"
            )

            summary = evaluate_file(source, "first", bootstrap_samples=10)

            self.assertEqual(summary["model"], "first")
            self.assertEqual(summary["dataset"]["rows"], 2)
            self.assertAlmostEqual(summary["metrics"]["mae"], 1.0)
            self.assertIn("sha256", summary["dataset"])

    def test_unknown_model_is_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / "held-out.csv"
            source.write_text("target_epoch,cams_pm25,persistence,known\n1,10,9,10\n2,11,10,11\n")
            with self.assertRaisesRegex(ValueError, "available models: known"):
                evaluate_file(source, "unknown", bootstrap_samples=0)

    def test_lists_all_prediction_columns(self):
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / "held-out.csv"
            source.write_text(
                "target_epoch,cams_pm25,persistence,z_model,a_model\n"
                "1,10,9,10,11\n2,11,10,11,12\n"
            )
            self.assertEqual(available_models(read_data(source)), ["a_model", "z_model"])


if __name__ == "__main__":
    unittest.main()
