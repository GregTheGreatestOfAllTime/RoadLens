import json
import tempfile
import unittest
import warnings
from pathlib import Path

from src.detectors import (
    Detection,
    DetectionFusion,
    FusedDetector,
    ModelRegistry,
    build_fused_detector,
    load_pipeline_config,
)


ROOT = Path(__file__).resolve().parents[1]
CLASSES = {
    "D00": 0,
    "D01": 1,
    "D10": 2,
    "D20": 3,
    "D40": 4,
    "D44": 5,
}


def make_detection(
    source,
    class_name="D40",
    confidence=0.8,
    bbox=(10, 10, 40, 40),
    mask=None,
):
    return Detection(
        class_id=CLASSES[class_name],
        class_name=class_name,
        confidence=confidence,
        bbox_xyxy=bbox,
        mask=mask,
        model_sources=[source],
        model_confidences={source: confidence},
    )


class FakeDetector:
    def __init__(self, name, detections):
        self.name = name
        self.detections = detections
        self.calls = []

    def predict(self, source, *, imgsz=640, conf=None, device=None):
        self.calls.append((source, imgsz, conf, device))
        return list(self.detections)


class DetectionFusionTests(unittest.TestCase):
    def fusion(self, thresholds=None, iou_threshold=0.5):
        return DetectionFusion(
            CLASSES,
            thresholds or {"primary": 0.25, "rdd": 0.25, "pothole": 0.28},
            iou_threshold,
        )

    def test_same_object_merges_boxes_and_preserves_independent_confidences(self):
        result = self.fusion().fuse({
            "primary": [make_detection("primary", "D40", 0.63, (10, 10, 40, 40))],
            "rdd": [make_detection("rdd", "D40", 0.91, (12, 10, 42, 40))],
            "pothole": [make_detection("pothole", "D40", 0.78, (11, 12, 41, 42))],
        })

        self.assertEqual(len(result), 1)
        fused = result[0]
        self.assertEqual(fused.bbox_xyxy, (11.0, 10.666666666666666, 41.0, 40.666666666666664))
        self.assertEqual(fused.model_sources, ["primary", "rdd", "pothole"])
        self.assertEqual(fused.model_confidences, {
            "primary": 0.63,
            "rdd": 0.91,
            "pothole": 0.78,
        })
        self.assertEqual(fused.confidence, 0.63)
        self.assertEqual(fused.model_agreement_count, 3)

    def test_different_objects_and_same_model_duplicates_remain_separate(self):
        result = self.fusion().fuse({
            "primary": [
                make_detection("primary", "D00", 0.8, (0, 0, 10, 10)),
                make_detection("primary", "D00", 0.7, (1, 1, 11, 11)),
                make_detection("primary", "D00", 0.7, (40, 40, 50, 50)),
            ],
            "rdd": [make_detection("rdd", "D00", 0.9, (0, 0, 10, 10))],
        })

        self.assertEqual(len(result), 3)
        self.assertEqual(sum(d.model_agreement_count == 2 for d in result), 1)
        self.assertEqual(sum(d.model_agreement_count == 1 for d in result), 2)

    def test_different_classes_never_merge_and_primary_only_labels_survive(self):
        result = self.fusion().fuse({
            "primary": [
                make_detection("primary", "D01", 0.7),
                make_detection("primary", "D44", 0.8),
            ],
            "rdd": [make_detection("rdd", "D00", 0.9)],
        })

        self.assertEqual(len(result), 3)
        self.assertEqual(
            {d.class_name for d in result},
            {"D00", "D01", "D44"},
        )
        self.assertEqual(
            [d.model_sources for d in result if d.class_name in {"D01", "D44"}],
            [["primary"], ["primary"]],
        )

    def test_confidence_thresholds_are_applied_independently_per_model(self):
        result = self.fusion(
            {"primary": 0.25, "rdd": 0.6, "pothole": 0.28}
        ).fuse({
            "primary": [make_detection("primary", "D40", 0.3)],
            "rdd": [make_detection("rdd", "D40", 0.59)],
        })

        self.assertEqual(len(result), 1)
        self.assertEqual(result[0].model_sources, ["primary"])
        self.assertEqual(result[0].confidence, 0.3)

    def test_explicit_call_threshold_overrides_model_defaults_consistently(self):
        detector = FusedDetector(
            detectors={
                "primary": FakeDetector(
                    "primary", [make_detection("primary", "D40", 0.2)]
                )
            },
            canonical_classes=CLASSES,
            confidence_thresholds={"primary": 0.25},
        )

        self.assertEqual(detector.predict("road.jpg", conf=0.1)[0].confidence, 0.2)

    def test_bad_class_and_provenance_are_rejected(self):
        with self.assertRaisesRegex(ValueError, "canonical RoadLens mapping"):
            self.fusion().fuse({
                "primary": [Detection(4, "D00", 0.8, (1, 1, 4, 4))]
            })
        with self.assertRaisesRegex(ValueError, "does not match"):
            self.fusion().fuse({
                "rdd": [make_detection("primary", "D40")]
            })

    def test_masks_attach_without_changing_scores_or_model_agreement(self):
        segment_mask = [[0, 1], [1, 0]]
        detector = FusedDetector(
            detectors={
                "primary": FakeDetector(
                    "primary", [make_detection("primary", "D40", 0.71)]
                ),
                "pothole": FakeDetector(
                    "pothole", [make_detection("pothole", "D40", 0.88)]
                ),
            },
            canonical_classes=CLASSES,
            confidence_thresholds={"primary": 0.25, "pothole": 0.28},
            segmentation_detector=FakeDetector(
                "pothole_segmentation",
                [make_detection(
                    "pothole_segmentation", "D40", 0.97, mask=segment_mask
                )],
            ),
            segmentation_threshold=0.25,
        )

        result = detector.predict_with_individuals("road.jpg", device="cpu")
        fused = result.detections[0]
        self.assertIs(fused.mask, segment_mask)
        self.assertEqual(fused.mask_source, "pothole_segmentation")
        self.assertEqual(fused.confidence, 0.71)
        self.assertEqual(fused.model_confidences, {
            "primary": 0.71,
            "pothole": 0.88,
        })
        self.assertEqual(fused.model_sources, ["primary", "pothole"])
        self.assertEqual(fused.model_agreement_count, 2)
        self.assertIn("pothole_segmentation", result.individual_detections)
        self.assertEqual(
            detector.detectors["pothole"].calls[0],
            ("road.jpg", 640, 0.28, "cpu"),
        )

    def test_missing_optional_checkpoint_warns_and_primary_inference_continues(self):
        raw = json.loads((ROOT / "configs/detectors.json").read_text())
        raw["fusion"]["models"] = ["primary", "rdd"]
        with tempfile.TemporaryDirectory() as folder:
            config_path = Path(folder) / "detectors.json"
            config_path.write_text(json.dumps(raw))
            config = load_pipeline_config(
                config_path, ROOT / "configs/classes.json"
            )
            registry = ModelRegistry()
            registry.register(
                "primary",
                lambda *_: FakeDetector(
                    "primary", [make_detection("primary", "D00", 0.8)]
                ),
            )

            def missing_rdd(*_):
                raise FileNotFoundError("missing test checkpoint")

            registry.register("rdd", missing_rdd)
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                detector = build_fused_detector(config, registry)

        self.assertTrue(any("optional" in str(w.message).lower() for w in caught))
        self.assertEqual(detector.predict("road.jpg")[0].class_name, "D00")

    def test_primary_only_fallback_configuration_remains_available(self):
        config = load_pipeline_config()
        self.assertIn("primary", config.fusion.models)
        raw = json.loads((ROOT / "configs/detectors.json").read_text())
        raw["fusion"]["models"] = ["primary"]
        raw["fusion"]["iou_threshold"] = 0.55
        with tempfile.TemporaryDirectory() as folder:
            fallback_path = Path(folder) / "detectors.json"
            fallback_path.write_text(json.dumps(raw))
            fallback = load_pipeline_config(
                fallback_path,
                ROOT / "configs/classes.json",
            )

        self.assertEqual(fallback.fusion.models, ("primary",))
        self.assertEqual(fallback.fusion.iou_threshold, 0.55)
        self.assertEqual(
            fallback.fusion.confidence_thresholds,
            config.fusion.confidence_thresholds,
        )

    def test_invalid_fusion_configuration_is_rejected(self):
        raw = json.loads((ROOT / "configs/detectors.json").read_text())
        raw["fusion"]["iou_threshold"] = 0
        with tempfile.TemporaryDirectory() as folder:
            config_path = Path(folder) / "detectors.json"
            config_path.write_text(json.dumps(raw))
            with self.assertRaisesRegex(ValueError, "IoU threshold"):
                load_pipeline_config(config_path, ROOT / "configs/classes.json")

        raw["fusion"]["iou_threshold"] = 0.5
        raw["fusion"]["models"] = ["primary", "pothole_segmentation"]
        with tempfile.TemporaryDirectory() as folder:
            config_path = Path(folder) / "detectors.json"
            config_path.write_text(json.dumps(raw))
            with self.assertRaisesRegex(ValueError, "unsupported detector names"):
                load_pipeline_config(config_path, ROOT / "configs/classes.json")


if __name__ == "__main__":
    unittest.main()
