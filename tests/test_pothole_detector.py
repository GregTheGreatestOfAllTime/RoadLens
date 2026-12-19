import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

from src.detectors import (
    PotholeYOLOAdapter,
    create_default_registry,
    load_pipeline_config,
)
from src.detectors.pothole import POTHOLE_CLASS_MAPPING


ROOT = Path(__file__).resolve().parents[1]
POTHOLE_WEIGHTS = ROOT / "models/pothole-yolov8m/best.pt"
CLASSES = {
    "D00": 0,
    "D01": 1,
    "D10": 2,
    "D20": 3,
    "D40": 4,
    "D44": 5,
}


class FakeBox:
    def __init__(self, class_id=0, confidence=0.91, coordinates=(10, 20, 100, 120)):
        self.cls = SimpleNamespace(item=lambda: class_id)
        self.conf = SimpleNamespace(item=lambda: confidence)
        self.xyxy = [SimpleNamespace(tolist=lambda: list(coordinates))]


class FakeModel:
    def __init__(self, names=None, boxes=None, orig_shape=(480, 640), error=None):
        self.names = {0: "pothole"} if names is None else names
        self.boxes = [FakeBox()] if boxes is None else boxes
        self.orig_shape = orig_shape
        self.error = error
        self.prediction_args = None

    def predict(self, **kwargs):
        self.prediction_args = kwargs
        if self.error:
            raise self.error
        return [SimpleNamespace(boxes=self.boxes, orig_shape=self.orig_shape)]


def make_model_factory(model):
    def factory(checkpoint):
        if not checkpoint:
            raise AssertionError("Model factory received an empty checkpoint path")
        return model
    return factory


class PotholeAdapterTests(unittest.TestCase):
    def adapter(self, checkpoint, model):
        return PotholeYOLOAdapter(
            checkpoint=checkpoint,
            canonical_classes=CLASSES,
            class_mapping=POTHOLE_CLASS_MAPPING,
            confidence_threshold=0.28,
            model_factory=make_model_factory(model),
        )

    def test_pothole_maps_to_d40_and_preserves_provenance(self):
        with tempfile.TemporaryDirectory() as folder:
            checkpoint = Path(folder) / "model.pt"
            checkpoint.touch()
            model = FakeModel(boxes=[FakeBox(confidence=0.734)])
            detector = self.adapter(checkpoint, model)
            detection = detector.predict("road.jpg", device="cpu")[0]
        self.assertEqual(detection.class_name, "D40")
        self.assertEqual(detection.class_id, CLASSES["D40"])
        self.assertEqual(detection.confidence, 0.734)
        self.assertEqual(detection.model_sources, ["pothole"])
        self.assertEqual(detection.model_confidences, {"pothole": 0.734})
        self.assertEqual(detection.bbox_xyxy, (10.0, 20.0, 100.0, 120.0))
        self.assertEqual(model.prediction_args["conf"], 0.28)
        self.assertEqual(model.prediction_args["device"], "cpu")

    def test_missing_checkpoint_is_reported_clearly(self):
        with tempfile.TemporaryDirectory() as folder:
            with self.assertRaisesRegex(FileNotFoundError, "Specialist pothole checkpoint"):
                PotholeYOLOAdapter(
                    checkpoint=Path(folder) / "missing.pt",
                    canonical_classes=CLASSES,
                )

    def test_invalid_source_mapping_is_rejected(self):
        with tempfile.TemporaryDirectory() as folder:
            checkpoint = Path(folder) / "model.pt"
            checkpoint.touch()
            with self.assertRaisesRegex(ValueError, "map pothole to D40"):
                PotholeYOLOAdapter(
                    checkpoint=checkpoint,
                    canonical_classes=CLASSES,
                    class_mapping={"Pothole": "D40"},
                    model_factory=make_model_factory(FakeModel()),
                )

    def test_checkpoint_names_must_match_the_verified_pothole_label(self):
        with tempfile.TemporaryDirectory() as folder:
            checkpoint = Path(folder) / "model.pt"
            checkpoint.touch()
            with self.assertRaisesRegex(ValueError, "names do not match"):
                self.adapter(checkpoint, FakeModel(names={0: "road damage"}))

    def test_invalid_original_pixel_coordinates_are_rejected(self):
        with tempfile.TemporaryDirectory() as folder:
            checkpoint = Path(folder) / "model.pt"
            checkpoint.touch()
            model = FakeModel(boxes=[FakeBox(coordinates=(10, 20, 641, 120))])
            with self.assertRaisesRegex(ValueError, "original-image pixel coordinates"):
                self.adapter(checkpoint, model).predict("road.jpg")

    def test_inference_runtime_error_has_detector_context(self):
        with tempfile.TemporaryDirectory() as folder:
            checkpoint = Path(folder) / "model.pt"
            checkpoint.touch()
            model = FakeModel(error=RuntimeError("test inference failure"))
            with self.assertRaisesRegex(RuntimeError, "Specialist pothole inference failed"):
                self.adapter(checkpoint, model).predict("road.jpg")

    def test_config_and_registry_enable_specialist_independently(self):
        config = load_pipeline_config()
        self.assertTrue(config.switches["use_pothole_detector"])
        self.assertEqual(config.models["pothole"].confidence_threshold, 0.28)
        self.assertEqual(config.models["pothole"].class_mapping, {"pothole": "D40"})
        detector = create_default_registry().load("pothole", config)
        self.assertEqual(detector.name, "pothole")

    @unittest.skipUnless(POTHOLE_WEIGHTS.is_file(), "Pothole checkpoint not downloaded")
    def test_downloaded_checkpoint_loads_and_runs_on_cpu(self):
        config = load_pipeline_config()
        detector = create_default_registry().load("pothole", config)
        self.assertEqual(detector.model.task, "detect")
        self.assertEqual(detector.model.names, {0: "pothole"})
        image = ROOT / "sample_images" / "India_000004.jpg"
        raw_result = detector.model.predict(
            source=str(image),
            imgsz=640,
            conf=0.001,
            batch=1,
            verbose=False,
            device="cpu",
        )[0]
        detections = detector.predict(image, imgsz=640, conf=0.001, device="cpu")
        from PIL import Image

        with Image.open(image) as frame:
            width, height = frame.size
        expected_boxes = [
            tuple(float(value) for value in box.xyxy[0].tolist())
            for box in raw_result.boxes
        ]
        self.assertTrue(expected_boxes, "Low-threshold inference should expose boxes to validate")
        self.assertEqual([detection.bbox_xyxy for detection in detections], expected_boxes)
        for detection in detections:
            x1, y1, x2, y2 = detection.bbox_xyxy
            self.assertGreaterEqual(x1, 0)
            self.assertGreaterEqual(y1, 0)
            self.assertLessEqual(x2, width)
            self.assertLessEqual(y2, height)
            self.assertEqual(detection.class_name, "D40")
            self.assertEqual(detection.model_sources, ["pothole"])


if __name__ == "__main__":
    unittest.main()
