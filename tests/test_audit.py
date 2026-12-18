import tempfile
import unittest
from pathlib import Path

import numpy as np
from ultralytics.engine.results import Boxes

from src.audit import Tracks, summarize
from src.segment_report import read
from src.video_gps import write_csv


class TrackingTests(unittest.TestCase):
    def test_class_separation_and_gap(self):
        tracker = Tracks()
        boxes = Boxes(np.array([[0, 0, 30, 30, .45, cls] for cls in (0, 1)],
                               dtype=np.float32), (100, 100))
        first = tracker.assign(boxes, 0, "1")
        self.assertNotIn(None, first)
        self.assertNotEqual(first[0], first[1])
        self.assertEqual(first, tracker.assign(boxes, .25, "1"))
        self.assertNotEqual(first, tracker.assign(boxes, 3, "1"))
        self.assertNotEqual(tracker.assign(boxes, 3.25, "1"), tracker.assign(boxes, 3.5, "2"))

    def test_track_rank_and_coverage(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            a, b = "L001-S00001", "L001-S00002"
            write_csv(root / "segments.csv", [dict(segment_id=a), dict(segment_id=b)])
            write_csv(root / "route.csv", [dict(leg=1, distance_m=d) for d in (0, 107)])
            summarize(root, {"1": dict(segment_id=b, score=2),
                             "2": dict(segment_id="", score=6)})
            first, second = read(root / "segments.csv")
            self.assertEqual(first["track_count"], "0")
            self.assertEqual(second["track_rank"], "1")
            self.assertEqual(float(second["route_span_m"]), 7)
            self.assertEqual(second["partial"], "True")
