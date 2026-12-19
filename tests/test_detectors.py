import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

from src.detectors import (
    Detection,
    ModelRegistry,
    YOLO11Adapter,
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
IDENTITY_MAPPING = {name: name for name in CLASSES}


class FakeBox:
    def __init__(self, class_id, confidence, coordinates):
        self.cls = SimpleNamespace(item=lambda: class_id)
        self.conf = SimpleNamespace(item=lambda: confidence)
        self.xyxy = [SimpleNamespace(tolist=lambda: list(coordinates))]


class FakeModel:
    def __init__(self, names, boxes):
        self.names = names
        self.boxes = boxes
        self.prediction_args = None

    def predict(self, **kwargs):
        self.prediction_args = kwargs
        return [SimpleNamespace(boxes=self.boxes)]


def make_model_factory(model):
    def factory(checkpoint):
        if not checkpoint:
            raise AssertionError("Model factory received an empty checkpoint path")
        return model
    return factory


class DetectorConfigTests(unittest.TestCase):
    def test_default_configuration_enables_primary_and_rdd_with_six_labels(self):
        config = load_pipeline_config()
        self.assertEqual(config.canonical_classes, CLASSES)
        self.assertEqual(config.switches["use_primary_detector"], True)
        self.assertEqual(config.switches["use_rdd_detector"], True)
        self.assertEqual(config.switches["use_pothole_detector"], True)
        self.assertEqual(
            [name for name, enabled in config.switches.items() if enabled],
            ["use_primary_detector", "use_rdd_detector", "use_pothole_detector"],
        )
        self.assertEqual(config.models["primary"].class_mapping, IDENTITY_MAPPING)

    def test_registry_loads_registered_enabled_detectors_by_name(self):
        config = load_pipeline_config()
        registry = ModelRegistry()
        registry.register("primary", lambda *_: SimpleNamespace(name="primary"))
        registry.register("rdd", lambda *_: SimpleNamespace(name="rdd"))
        registry.register("pothole", lambda *_: SimpleNamespace(name="pothole"))
        detectors = registry.load_enabled(config)
        self.assertEqual(list(detectors), ["primary", "rdd", "pothole"])
        self.assertEqual(detectors["primary"].name, "primary")
        self.assertEqual(detectors["rdd"].name, "rdd")
        self.assertEqual(detectors["pothole"].name, "pothole")

    def test_missing_checkpoint_raises_file_not_found(self):
        with tempfile.TemporaryDirectory() as folder:
            with self.assertRaises(FileNotFoundError):
                YOLO11Adapter(
                    checkpoint=Path(folder) / "missing.pt",
                    name="primary",
                    canonical_classes=CLASSES,
                    class_mapping=IDENTITY_MAPPING,
                    confidence_threshold=0.25,
                )

    def test_incorrect_checkpoint_class_mapping_is_rejected(self):
        with tempfile.TemporaryDirectory() as folder:
            checkpoint = Path(folder) / "model.pt"
            checkpoint.touch()
            model = FakeModel(
                {class_id: name for class_id, name in enumerate(CLASSES)},
                boxes=[],
            )
            mapping = dict(IDENTITY_MAPPING)
            mapping["D00"] = "D01"
            with self.assertRaisesRegex(ValueError, "cover each RoadLens class"):
                YOLO11Adapter(
                    checkpoint=checkpoint,
                    name="primary",
                    canonical_classes=CLASSES,
                    class_mapping=mapping,
                    confidence_threshold=0.25,
                    model_factory=make_model_factory(model),
                )

    def test_unknown_label_in_configuration_is_rejected(self):
        raw = json.loads((ROOT / "configs/detectors.json").read_text())
        raw["models"]["rdd"]["class_mapping"] = {"D00": "unknown"}
        with tempfile.TemporaryDirectory() as folder:
            config_path = Path(folder) / "detectors.json"
            config_path.write_text(json.dumps(raw))
            with self.assertRaisesRegex(ValueError, "unknown RoadLens label"):
                load_pipeline_config(config_path, ROOT / "configs/classes.json")

    def test_canonical_class_ids_cannot_be_changed(self):
        raw_classes = dict(CLASSES)
        raw_classes["D44"] = 4
        raw_classes["D40"] = 5
        with tempfile.TemporaryDirectory() as folder:
            classes_path = Path(folder) / "classes.json"
            classes_path.write_text(json.dumps(raw_classes))
            with self.assertRaisesRegex(ValueError, "must remain unchanged"):
                load_pipeline_config(ROOT / "configs/detectors.json", classes_path)

    def test_adapter_normalizes_predictions_and_keeps_ultralytics_call_shape(self):
        with tempfile.TemporaryDirectory() as folder:
            checkpoint = Path(folder) / "model.pt"
            checkpoint.touch()
            model = FakeModel(
                {class_id: name for class_id, name in enumerate(CLASSES)},
                [FakeBox(4, 0.87, (1.0, 2.0, 30.0, 40.0))],
            )
            detector = YOLO11Adapter(
                checkpoint=checkpoint,
                name="primary",
                canonical_classes=CLASSES,
                class_mapping=IDENTITY_MAPPING,
                confidence_threshold=0.25,
                model_factory=make_model_factory(model),
            )
            output = detector.predict("frame.jpg", imgsz=640, device="cpu")

        self.assertEqual(len(output), 1)
        detection = output[0]
        self.assertEqual(detection, Detection(
            class_id=4,
            class_name="D40",
            confidence=0.87,
            bbox_xyxy=(1.0, 2.0, 30.0, 40.0),
            model_sources=["primary"],
            model_confidences={"primary": 0.87},
        ))
        self.assertEqual(model.prediction_args, {
            "source": "frame.jpg",
            "imgsz": 640,
            "conf": 0.25,
            "batch": 1,
            "verbose": False,
            "device": "cpu",
        })

    def test_call_threshold_overrides_configured_threshold(self):
        with tempfile.TemporaryDirectory() as folder:
            checkpoint = Path(folder) / "model.pt"
            checkpoint.touch()
            model = FakeModel(
                {class_id: name for class_id, name in enumerate(CLASSES)},
                boxes=[],
            )
            detector = YOLO11Adapter(
                checkpoint=checkpoint,
                name="primary",
                canonical_classes=CLASSES,
                class_mapping=IDENTITY_MAPPING,
                confidence_threshold=0.25,
                model_factory=make_model_factory(model),
            )
            detector.predict("frame.jpg", conf=0.1)
        self.assertEqual(model.prediction_args["conf"], 0.1)


if __name__ == "__main__":
    unittest.main()
