import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
import torch

from src import lane_quality


class SyntheticLane(torch.nn.Module):
    def forward(self, x):
        lane = (x[:, :1] > 0).float()
        return torch.cat((1 - lane, lane), dim=1)


class LaneTests(unittest.TestCase):
    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.path = Path(folder.name) / 'yolop.torchscript'
        self.frame = np.zeros((360, 640, 3), np.uint8)

    def load(self):
        with patch.object(lane_quality, '_MODEL', self.path):
            return lane_quality.load_lane_model()

    def test_missing_model_is_unassessed(self):
        self.assertIsNone(self.load()(self.frame))

    def test_coverage_contrast_and_bgr_order(self):
        try:
            from torch.jit import trace
        except ImportError:
            from torch.jit._trace import trace
        model = trace(SyntheticLane(), torch.zeros(1, 3, 384, 640))
        model.save(str(self.path))
        assess = self.load()
        self.frame[180:, 200:208] = 255
        self.assertEqual(assess(self.frame), (1.0, 1.0))
        self.frame[225:315] = 0
        self.frame[:, 200:208, :2] = 0
        continuity, contrast = assess(self.frame)
        self.assertEqual(continuity, 0.5)
        self.assertAlmostEqual(contrast, 76 / 255)

    def test_absent_sparse_ambiguous_or_invisible(self):
        scores = np.zeros((2, 360, 640), np.float32)
        for height, confidence, brightness in [(0, 1, 255), (5, 1, 255),
                                               (180, .51, 255), (180, 1, 3)]:
            scores[1, 180:180 + height, 200:208] = confidence
            scores[0] = 1 - scores[1]
            self.frame[180:, 200:208] = brightness
            with self.subTest(height=height, confidence=confidence):
                self.assertIsNone(lane_quality._measure(self.frame, scores))
