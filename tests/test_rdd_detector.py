import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

from src.detectors import (
    RDD2022YOLOAdapter,
    create_default_registry,
    load_pipeline_config,
)
from src.detectors.rdd import RDD2022_CLASS_MAPPING


ROOT = Path(__file__).resolve().parents[1]
RDD_WEIGHTS = ROOT / "models/rdd2022-yolov8s/best.pt"
EXPECTED_MAPPING = {
    "longitudinal_crack": "D00",
    "transverse_crack": "D10",
    "alligator_crack": "D20",
    "pothole": "D40",
}


class FakeBox:
    def __init__(self, class_id, confidence, coordinates):
        self.cls = SimpleNamespace(item=lambda: class_id)
        self.conf = SimpleNamespace(item=lambda: confidence)
        self.xyxy = [SimpleNamespace(tolist=lambda: list(coordinates))]


class FakeModel:
    def __init__(self, names, boxes, orig_shape=(480, 640)):
        self.names = names
        self.boxes = boxes
        self.orig_shape = orig_shape
        self.prediction_args = None

    def predict(self, **kwargs):
        self.prediction_args = kwargs
        return [SimpleNamespace(boxes=self.boxes, orig_shape=self.orig_shape)]


def make_model_factory(model):
    def factory(checkpoint):
        if not checkpoint:
            raise AssertionError("Model factory received an empty checkpoint path")
        return model
    return factory


class RDDAdapterTests(unittest.TestCase):
    def adapter(self, checkpoint, model):
        return RDD2022YOLOAdapter(
            checkpoint=checkpoint,
            canonical_classes={
                "D00": 0,
                "D01": 1,
                "D10": 2,
                "D20": 3,
                "D40": 4,
                "D44": 5,
            },
            class_mapping=EXPECTED_MAPPING,
            confidence_threshold=0.25,
            model_factory=make_model_factory(model),
        )

    def test_explicit_four_class_mapping(self):
        self.assertEqual(RDD2022_CLASS_MAPPING, EXPECTED_MAPPING)
        config = load_pipeline_config()
        self.assertEqual(config.models["rdd"].class_mapping, EXPECTED_MAPPING)
        self.assertEqual(config.models["primary"].class_mapping["D01"], "D01")
        self.assertEqual(config.models["primary"].class_mapping["D44"], "D44")

    def test_actual_names_mapping_not_class_index_assumptions(self):
        with tempfile.TemporaryDirectory() as folder:
            checkpoint = Path(folder) / "model.pt"
            checkpoint.touch()
            model = FakeModel(
                {
                    3: "pothole",
                    1: "transverse_crack",
                    0: "longitudinal_crack",
                    2: "alligator_crack",
                },
                [FakeBox(1, 0.82, (12, 24, 120, 180))],
            )
            detector = self.adapter(checkpoint, model)
            detections = detector.predict("frame.jpg", device="cpu")

        self.assertEqual(detections[0].class_name, "D10")
        self.assertEqual(detections[0].class_id, 2)
        self.assertEqual(detections[0].confidence, 0.82)
        self.assertEqual(detections[0].model_sources, ["rdd"])
        self.assertEqual(detections[0].model_confidences, {"rdd": 0.82})
        self.assertEqual(detections[0].bbox_xyxy, (12.0, 24.0, 120.0, 180.0))
        self.assertEqual(model.prediction_args["conf"], 0.25)
        self.assertEqual(model.prediction_args["device"], "cpu")

    def test_box_bounds_are_validated_in_original_pixel_space(self):
        with tempfile.TemporaryDirectory() as folder:
            checkpoint = Path(folder) / "model.pt"
            checkpoint.touch()
            names = {
                0: "longitudinal_crack",
                1: "transverse_crack",
                2: "alligator_crack",
                3: "pothole",
            }
            model = FakeModel(names, [FakeBox(3, 0.9, (610, 450, 639, 479))])
            detection = self.adapter(checkpoint, model).predict("frame.jpg")[0]
            self.assertEqual(detection.bbox_xyxy, (610.0, 450.0, 639.0, 479.0))

            model.boxes = [FakeBox(3, 0.9, (610, 450, 641, 479))]
            with self.assertRaisesRegex(ValueError, "original-image pixel coordinates"):
                self.adapter(checkpoint, model).predict("frame.jpg")

    def test_missing_checkpoint_is_reported_clearly(self):
        with tempfile.TemporaryDirectory() as folder:
            with self.assertRaisesRegex(FileNotFoundError, "RDD2022 YOLOv8s checkpoint"):
                RDD2022YOLOAdapter(
                    checkpoint=Path(folder) / "missing.pt",
                    canonical_classes={"D00": 0, "D10": 2, "D20": 3, "D40": 4},
                    class_mapping=EXPECTED_MAPPING,
                )

    @unittest.skipUnless(RDD_WEIGHTS.is_file(), "RDD2022 checkpoint not downloaded")
    def test_downloaded_checkpoint_loads_and_runs_on_cpu(self):
        config = load_pipeline_config()
        detector = create_default_registry().load("rdd", config)
        self.assertEqual(detector.source_names_by_id, {
            0: "longitudinal_crack",
            1: "transverse_crack",
            2: "alligator_crack",
            3: "pothole",
        })
        image = ROOT / "sample_images" / "India_000004.jpg"
        native_result = detector.model.predict(
            source=str(image), imgsz=640, conf=0.25, batch=1,
            verbose=False, device="cpu",
        )[0]
        detections = detector.predict(image, imgsz=640, device="cpu")
        from PIL import Image

        with Image.open(image) as frame:
            width, height = frame.size
        self.assertEqual(native_result.orig_shape, (height, width))
        native_boxes = [
            tuple(float(value) for value in box.xyxy[0].tolist())
            for box in native_result.boxes
        ]
        self.assertEqual([detection.bbox_xyxy for detection in detections], native_boxes)
        for detection in detections:
            x1, y1, x2, y2 = detection.bbox_xyxy
            self.assertGreaterEqual(x1, 0)
            self.assertGreaterEqual(y1, 0)
            self.assertLessEqual(x2, width)
            self.assertLessEqual(y2, height)
            self.assertTrue(any(value > 1 for value in detection.bbox_xyxy))
            self.assertEqual(detection.model_sources, ["rdd"])


if __name__ == "__main__":
    unittest.main()
