import tempfile
import unittest
import warnings
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from src.detectors import (
    Detection,
    ModelRegistry,
    P2PotholeYOLOAdapter,
    build_fused_detector,
    create_default_registry,
    load_pipeline_config,
)
from src.detectors.pothole import P2_POTHOLE_CHECKPOINT_SHA256


ROOT = Path(__file__).resolve().parents[1]
CLASSES = {
    "D00": 0,
    "D01": 1,
    "D10": 2,
    "D20": 3,
    "D40": 4,
    "D44": 5,
}


class FakeBox:
    def __init__(self, class_id=0, confidence=0.73, coordinates=(10, 20, 100, 120)):
        self.cls = SimpleNamespace(item=lambda: class_id)
        self.conf = SimpleNamespace(item=lambda: confidence)
        self.xyxy = [SimpleNamespace(tolist=lambda: list(coordinates))]


class FakeModel:
    names = {0: "pothole"}
    orig_shape = (480, 640)

    def __init__(self, boxes=None):
        self.boxes = [FakeBox()] if boxes is None else boxes
        self.prediction_args = None

    def predict(self, **kwargs):
        self.prediction_args = kwargs
        return [SimpleNamespace(boxes=self.boxes, orig_shape=self.orig_shape)]


class FakeDetector:
    def __init__(self, name):
        self.name = name

    def predict(self, source, *, imgsz=640, conf=None, device=None):
        return []


class P2PotholeDetectorTests(unittest.TestCase):
    def test_class_zero_maps_to_d40_and_returns_roadlens_detection(self):
        with tempfile.TemporaryDirectory() as folder:
            checkpoint = Path(folder) / "p2.pt"
            checkpoint.write_bytes(b"test checkpoint")
            model = FakeModel()
            with patch(
                "src.detectors.pothole.checkpoint_sha256",
                return_value=P2_POTHOLE_CHECKPOINT_SHA256,
            ):
                detector = P2PotholeYOLOAdapter(
                    checkpoint=checkpoint,
                    canonical_classes=CLASSES,
                    model_factory=lambda _: model,
                )

        detections = detector.predict("sample.jpg", device="cpu")
        self.assertEqual(detections, [
            Detection(
                class_id=4,
                class_name="D40",
                confidence=0.73,
                bbox_xyxy=(10.0, 20.0, 100.0, 120.0),
                model_sources=["p2_pothole"],
                model_confidences={"p2_pothole": 0.73},
            )
        ])
        self.assertEqual(model.prediction_args["conf"], 0.25)
        self.assertEqual(model.prediction_args["device"], "cpu")

    def test_hash_mismatch_fails_before_model_loading(self):
        with tempfile.TemporaryDirectory() as folder:
            checkpoint = Path(folder) / "wrong.pt"
            checkpoint.write_bytes(b"not the selected P2 checkpoint")

            def model_factory(_):
                raise AssertionError("checkpoint must be verified before model loading")

            with self.assertRaisesRegex(ValueError, "Checkpoint SHA-256 mismatch"):
                P2PotholeYOLOAdapter(
                    checkpoint=checkpoint,
                    canonical_classes=CLASSES,
                    model_factory=model_factory,
                )

    def test_missing_checkpoint_is_reported_before_model_loading(self):
        with tempfile.TemporaryDirectory() as folder:
            with self.assertRaisesRegex(
                FileNotFoundError, "Specialist pothole checkpoint does not exist"
            ):
                P2PotholeYOLOAdapter(
                    checkpoint=Path(folder) / "missing.pt",
                    canonical_classes=CLASSES,
                    model_factory=lambda _: self.fail("model must not be loaded"),
                )

    def test_default_registry_loads_p2_as_a_separate_detector(self):
        config = load_pipeline_config(ROOT / "configs/detectors.stage9-p2.json")
        registry = create_default_registry()

        with patch("src.detectors.registry.P2PotholeYOLOAdapter") as adapter_factory:
            adapter_factory.return_value = FakeDetector("p2_pothole")
            detector = registry.load("p2_pothole", config)

        self.assertEqual(detector.name, "p2_pothole")
        adapter_factory.assert_called_once_with(
            checkpoint=ROOT / (
                "results/benchmarks/stage8-d40/training_outputs/checkpoint_binaries/"
                "P2_verified_yolov8s_specialist/weights/best.pt"
            ),
            canonical_classes=config.canonical_classes,
            class_mapping={"pothole": "D40"},
            confidence_threshold=0.25,
        )

    def test_missing_optional_candidate_is_skipped_with_warning(self):
        config = load_pipeline_config(ROOT / "configs/detectors.stage9-p2.json")
        models = dict(config.models)
        models["p2_pothole"] = replace(
            models["p2_pothole"],
            checkpoint="missing/p2.pt",
        )
        config = replace(config, models=models)

        registry = ModelRegistry()
        for name in ("primary", "rdd", "pothole"):
            registry.register(name, lambda *_args, name=name: FakeDetector(name))

        def missing_candidate(*_args):
            raise FileNotFoundError("missing P2 checkpoint")

        registry.register("p2_pothole", missing_candidate)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            fused = build_fused_detector(config, registry)

        self.assertNotIn("p2_pothole", fused.detectors)
        self.assertTrue(
            any("optional 'p2_pothole'" in str(item.message).lower() for item in caught)
        )


if __name__ == "__main__":
    unittest.main()
