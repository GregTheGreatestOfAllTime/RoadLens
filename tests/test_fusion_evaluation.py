import json
import tempfile
import unittest
from pathlib import Path

from examples.evaluate_fusion import (
    _select_thresholds,
    _start_test_evaluation,
    _validate_test_freeze,
    evaluate_predictions,
    sha256_file,
)
from src.detectors import Detection


CLASSES = {"D00": 0, "D01": 1, "D10": 2, "D20": 3, "D40": 4, "D44": 5}


def detection(source, confidence, bbox):
    return Detection(
        class_id=4,
        class_name="D40",
        confidence=confidence,
        bbox_xyxy=bbox,
        model_sources=[source],
        model_confidences={source: confidence},
    )


class FusionEvaluationTests(unittest.TestCase):
    def test_test_evaluation_requires_unchanged_validation_freeze(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            archive = root / "dataset.zip"
            config = root / "detectors.json"
            output = root / "results"
            freeze_path = output / "validation_freeze.json"
            archive.write_bytes(b"frozen archive")
            config.write_text('{"fusion": "frozen"}', encoding="utf-8")
            test_manifest = Path(__file__).resolve().parents[1] / "data/splits/test.txt"
            output.mkdir()
            freeze_path.write_text(json.dumps({
                "archive_sha256": sha256_file(archive),
                "config_sha256": sha256_file(config),
                "split_manifest_sha256": {"test": sha256_file(test_manifest)},
            }), encoding="utf-8")

            validated = _validate_test_freeze(
                archive, config, output, freeze_path
            )
            self.assertEqual(validated["archive_sha256"], sha256_file(archive))
            marker = _start_test_evaluation(output, {"status": "started"})
            self.assertTrue(marker.is_file())
            with self.assertRaisesRegex(RuntimeError, "already started"):
                _start_test_evaluation(output, {"status": "started"})

            config.write_text('{"fusion": "changed"}', encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "configuration changed"):
                _validate_test_freeze(archive, config, output, freeze_path)

    def test_threshold_selection_uses_validation_only(self):
        ids = {"train": ["train"], "val": ["positive", "negative"]}
        ground_truth = {
            "train": {
                "train": [detection("pothole", 1.0, (0, 0, 10, 10))],
            },
            "val": {
                "positive": [detection("pothole", 1.0, (0, 0, 10, 10))],
                "negative": [],
            },
        }
        predictions = {
            "train": {
                "pothole": {
                    "train": [
                        detection("pothole", 0.08, (0, 0, 10, 10)),
                        detection("pothole", 0.15, (20, 20, 30, 30)),
                    ],
                },
            },
            "val": {
                "pothole": {
                    "positive": [detection("pothole", 0.15, (0, 0, 10, 10))],
                    "negative": [detection("pothole", 0.07, (20, 20, 30, 30))],
                },
            },
        }

        threshold, sweep = _select_thresholds(
            ground_truth,
            predictions,
            ids,
            "pothole",
            ("D40",),
        )

        self.assertEqual(threshold, 0.1)
        self.assertEqual(sweep[0]["validation"]["f1"], 2 / 3)
        self.assertEqual(sweep[1]["validation"]["f1"], 1.0)

    def test_metrics_include_support_false_positives_and_false_negatives(self):
        image_ids = ["positive", "negative"]
        ground_truth = {
            "positive": [detection("primary", 1.0, (0, 0, 10, 10))],
            "negative": [],
        }
        predictions = {
            "positive": [detection("primary", 0.8, (0, 0, 10, 10))],
            "negative": [detection("primary", 0.7, (20, 20, 30, 30))],
        }

        result = evaluate_predictions(
            ground_truth,
            predictions,
            image_ids,
            ("D40",),
            CLASSES,
        )

        pothole = result["per_class"]["D40"]
        self.assertEqual(pothole["support"], 1)
        self.assertEqual(pothole["true_positives"], 1)
        self.assertEqual(pothole["false_positives"], 1)
        self.assertEqual(pothole["false_negatives"], 0)
        self.assertEqual(result["precision"], 0.5)
        self.assertEqual(result["recall"], 1.0)

    def test_fused_ap_uses_model_priority_not_cross_model_confidence_comparison(self):
        image_ids = ["road"]
        ground_truth = {
            "road": [detection("rdd", 1.0, (20, 20, 30, 30))],
        }
        predictions = {
            "road": [
                detection("primary", 0.01, (0, 0, 10, 10)),
                detection("rdd", 0.99, (20, 20, 30, 30)),
            ],
        }

        source_score_order = evaluate_predictions(
            ground_truth, predictions, image_ids, ("D40",), CLASSES, fused=False
        )
        priority_order = evaluate_predictions(
            ground_truth, predictions, image_ids, ("D40",), CLASSES, fused=True
        )

        self.assertEqual(source_score_order["mAP50"], 1.0)
        self.assertLess(priority_order["mAP50"], source_score_order["mAP50"])
        self.assertEqual(priority_order["per_class"]["D40"]["false_positives"], 1)


if __name__ == "__main__":
    unittest.main()
