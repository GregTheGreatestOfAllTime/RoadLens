import tempfile
import unittest
import warnings
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from src.enhancement.config import EnhancementConfig
from src.enhancement.retinexformer import RetinexformerEnhancer
from src.enhancement.visibility import VisibilityAwareEnhancer
from src.detectors.fusion import FusedDetector


class IdentityModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.seen = None

    def forward(self, image):
        self.seen = image.detach().cpu().clone()
        return image


class FailingEnhancer:
    def enhance(self, image, *, color_order="BGR"):
        raise RuntimeError("inference failed")


class CapturingDetector:
    name = "primary"

    def __init__(self):
        self.source = None

    def predict(self, source, *, imgsz=640, conf=None, device=None):
        self.source = source
        return []


class ManualPreprocessor:
    def __init__(self, processed):
        self.processed = processed
        self.manual = None

    def process(self, source, *, manual=False):
        self.manual = manual
        return SimpleNamespace(
            image=self.processed,
            metadata={"checkpoint": "unit-test.pth"},
        )


class RetinexformerTests(unittest.TestCase):
    def build_enhancer(self, directory, model):
        checkpoint = Path(directory) / "test.pth"
        torch.save({}, checkpoint)
        config = EnhancementConfig(checkpoint=checkpoint, device="cpu")
        return config, RetinexformerEnhancer(config, model_factory=lambda: model)

    def test_inference_is_lazy_preserves_dimensions_and_rgb_order(self):
        with tempfile.TemporaryDirectory() as directory:
            _, enhancer = self.build_enhancer(directory, IdentityModel())
            image = np.zeros((7, 9, 3), dtype=np.uint8)
            image[2, 3] = [10, 20, 30]

            self.assertIsNone(enhancer._model)
            result = enhancer.enhance(image, color_order="BGR")

        self.assertEqual(result.shape, image.shape)
        self.assertEqual(result.dtype, image.dtype)
        np.testing.assert_array_equal(result, image)
        np.testing.assert_allclose(
            enhancer._model.seen[0, :, 2, 3].numpy(),
            np.array([30, 20, 10], dtype=np.float32) / 255,
        )

    def test_auto_mode_only_enhances_dark_frames_and_records_checkpoint(self):
        with tempfile.TemporaryDirectory() as directory:
            config, model = self.build_enhancer(directory, IdentityModel())
            preprocessor = VisibilityAwareEnhancer(
                EnhancementConfig(
                    enabled=True,
                    checkpoint=config.checkpoint,
                    device="cpu",
                ),
                enhancer=model,
            )
            bright = np.full((32, 48, 3), 180, dtype=np.uint8)
            bright_result = preprocessor.process(bright)
            dark = np.full((32, 48, 3), 20, dtype=np.uint8)
            dark_result = preprocessor.process(dark)

        self.assertFalse(bright_result.metadata.applied)
        self.assertEqual(bright_result.metadata.reason, "not_dark")
        self.assertIs(bright_result.image, bright)
        self.assertTrue(dark_result.metadata.applied)
        self.assertEqual(dark_result.metadata.reason, "dark_frame")
        self.assertEqual(dark_result.metadata.checkpoint, "test.pth")
        self.assertEqual(dark_result.metadata.preprocessing_mode, config.preprocessing_mode)
        np.testing.assert_array_equal(dark_result.image, dark)

    def test_manual_override_works_when_disabled_and_failure_falls_back(self):
        with tempfile.TemporaryDirectory() as directory:
            config, model = self.build_enhancer(directory, IdentityModel())
            preprocessor = VisibilityAwareEnhancer(config, enhancer=model)
            bright = np.full((32, 48, 3), 180, dtype=np.uint8)
            manual_result = preprocessor.process(bright, manual=True)
            failing = VisibilityAwareEnhancer(config, enhancer=FailingEnhancer())
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                failed_result = failing.process(bright, manual=True)

        self.assertTrue(manual_result.metadata.applied)
        self.assertEqual(manual_result.metadata.reason, "manual_override")
        self.assertTrue(failed_result.metadata.error.startswith("RuntimeError:"))
        self.assertEqual(failed_result.metadata.reason, "enhancement_failed")
        self.assertIs(failed_result.image, bright)
        self.assertTrue(any("using original image" in str(item.message) for item in caught))

    def test_disabled_auto_mode_does_not_read_or_modify_source(self):
        image = np.full((32, 48, 3), 10, dtype=np.uint8)
        preprocessor = VisibilityAwareEnhancer(EnhancementConfig(enabled=False))

        result = preprocessor.process(image)

        self.assertIs(result.image, image)
        self.assertFalse(result.metadata.applied)
        self.assertEqual(result.metadata.reason, "disabled")

    def test_fused_detector_passes_manual_override_and_records_preprocessing(self):
        original = np.zeros((4, 4, 3), dtype=np.uint8)
        processed = np.ones_like(original)
        preprocessor = ManualPreprocessor(processed)
        detector = CapturingDetector()
        fused = FusedDetector(
            detectors={"primary": detector},
            canonical_classes={"D40": 4},
            confidence_thresholds={"primary": 0.25},
            enhancer=preprocessor,
        )

        result = fused.predict_with_individuals(
            original, manual_enhancement=True, device="cpu"
        )

        self.assertTrue(preprocessor.manual)
        self.assertIs(detector.source, processed)
        self.assertEqual(result.enhancement, {"checkpoint": "unit-test.pth"})


if __name__ == "__main__":
    unittest.main()
