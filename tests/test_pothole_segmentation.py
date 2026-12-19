import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from src.detectors import (
    PotholeSegmentationAdapter,
    create_default_registry,
    load_pipeline_config,
)
from src.detectors.pothole_segmentation import POTHOLE_SEGMENTATION_CLASS_MAPPING


ROOT = Path(__file__).resolve().parents[1]
WEIGHTS = ROOT / "models/pothole-yolov8s-segmentation/best.pt"
CLASSES = {
    "D00": 0,
    "D01": 1,
    "D10": 2,
    "D20": 3,
    "D40": 4,
    "D44": 5,
}


class FakeBox:
    cls = SimpleNamespace(item=lambda: 0)
    conf = SimpleNamespace(item=lambda: 0.87)
    xyxy = [SimpleNamespace(tolist=lambda: [10.0, 20.0, 90.0, 120.0])]


class FakeModel:
    task = "segment"
    names = {0: "pothole"}

    def __init__(self, mask_shape=(480, 640), error=None, masks=True):
        self.error = error
        self.masks = masks
        self.prediction_args = None
        mask = torch.zeros((1, *mask_shape), dtype=torch.uint8)
        if mask_shape == (480, 640):
            mask[0, 30:70, 40:90] = 1
        self.result = SimpleNamespace(
            boxes=[FakeBox()],
            masks=SimpleNamespace(data=mask) if masks else None,
            orig_shape=(480, 640),
        )

    def predict(self, **kwargs):
        self.prediction_args = kwargs
        if self.error:
            raise self.error
        return [self.result]


def factory_for(model):
    def factory(checkpoint):
        if not checkpoint:
            raise AssertionError("Model factory received an empty checkpoint")
        return model
    return factory


class PotholeSegmentationAdapterTests(unittest.TestCase):
    def make_adapter(self, checkpoint, model):
        return PotholeSegmentationAdapter(
            checkpoint=checkpoint,
            canonical_classes=CLASSES,
            class_mapping=POTHOLE_SEGMENTATION_CLASS_MAPPING,
            confidence_threshold=0.25,
            model_factory=factory_for(model),
        )

    def test_mask_box_confidence_and_provenance_are_preserved(self):
        with tempfile.TemporaryDirectory() as folder:
            checkpoint = Path(folder) / "model.pt"
            checkpoint.touch()
            model = FakeModel()
            adapter = self.make_adapter(checkpoint, model)
            detection = adapter.predict("frame.jpg", device="cpu")[0]

        self.assertEqual(detection.class_name, "D40")
        self.assertEqual(detection.class_id, CLASSES["D40"])
        self.assertEqual(detection.confidence, 0.87)
        self.assertEqual(detection.model_sources, ["pothole_segmentation"])
        self.assertEqual(
            detection.model_confidences, {"pothole_segmentation": 0.87}
        )
        self.assertEqual(detection.bbox_xyxy, (10.0, 20.0, 90.0, 120.0))
        self.assertEqual(detection.mask.shape, (480, 640))
        self.assertEqual(detection.mask.dtype, np.dtype(bool))
        self.assertEqual(int(detection.mask.sum()), 2000)
        self.assertEqual(model.prediction_args["retina_masks"], True)
        self.assertEqual(model.prediction_args["iou"], 0.45)
        self.assertEqual(model.prediction_args["conf"], 0.25)
        self.assertEqual(model.prediction_args["device"], "cpu")

    def test_missing_checkpoint_is_reported(self):
        with tempfile.TemporaryDirectory() as folder:
            with self.assertRaisesRegex(FileNotFoundError, "segmentation checkpoint"):
                PotholeSegmentationAdapter(
                    checkpoint=Path(folder) / "missing.pt",
                    canonical_classes=CLASSES,
                )

    def test_invalid_mapping_and_wrong_model_metadata_are_rejected(self):
        with tempfile.TemporaryDirectory() as folder:
            checkpoint = Path(folder) / "model.pt"
            checkpoint.touch()
            with self.assertRaisesRegex(ValueError, "map pothole to D40"):
                PotholeSegmentationAdapter(
                    checkpoint=checkpoint,
                    canonical_classes=CLASSES,
                    class_mapping={"Pothole": "D40"},
                    model_factory=factory_for(FakeModel()),
                )
            bad_names = FakeModel()
            bad_names.names = {0: "road"}
            with self.assertRaisesRegex(ValueError, "names do not match"):
                self.make_adapter(checkpoint, bad_names)
            bad_task = FakeModel()
            bad_task.task = "detect"
            with self.assertRaisesRegex(ValueError, "task='segment'"):
                self.make_adapter(checkpoint, bad_task)

    def test_missing_or_misshaped_masks_are_rejected(self):
        with tempfile.TemporaryDirectory() as folder:
            checkpoint = Path(folder) / "model.pt"
            checkpoint.touch()
            with self.assertRaisesRegex(ValueError, "boxes without masks"):
                self.make_adapter(checkpoint, FakeModel(masks=False)).predict("frame.jpg")
            with self.assertRaisesRegex(ValueError, "dimensions do not match"):
                self.make_adapter(
                    checkpoint, FakeModel(mask_shape=(240, 320))
                ).predict("frame.jpg")

    def test_inference_errors_are_reported_with_model_context(self):
        with tempfile.TemporaryDirectory() as folder:
            checkpoint = Path(folder) / "model.pt"
            checkpoint.touch()
            model = FakeModel(error=RuntimeError("test failure"))
            with self.assertRaisesRegex(RuntimeError, "segmentation inference failed"):
                self.make_adapter(checkpoint, model).predict("frame.jpg")

    def test_segmentation_model_is_registered_but_disabled_by_default(self):
        config = load_pipeline_config()
        self.assertFalse(config.switches["use_pothole_segmentation"])
        self.assertEqual(
            config.models["pothole_segmentation"].class_mapping,
            {"pothole": "D40"},
        )
        self.assertEqual(
            config.models["pothole_segmentation"].checkpoint,
            "models/pothole-yolov8s-segmentation/best.pt",
        )
        with self.assertRaisesRegex(ValueError, "disabled by configuration"):
            create_default_registry().load("pothole_segmentation", config)

    @unittest.skipUnless(WEIGHTS.is_file(), "Segmentation checkpoint not downloaded")
    def test_downloaded_checkpoint_loads_with_existing_ultralytics(self):
        config = load_pipeline_config()
        enabled = replace(
            config,
            switches={**config.switches, "use_pothole_segmentation": True},
        )
        detector = create_default_registry().load("pothole_segmentation", enabled)
        self.assertEqual(detector.model.task, "segment")
        self.assertEqual(detector.model.names, {0: "pothole"})


if __name__ == "__main__":
    unittest.main()
