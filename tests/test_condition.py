import unittest
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from fastapi.testclient import TestClient
from PIL import Image

from src.inspections.api import create_app
from src.inspections.domain import POLICY
from src.inspections.ingest import convert_gpx


class ConditionTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.client = TestClient(create_app(self.root / "db", self.root),
                                 base_url="http://testserver/api/v1/")
        Image.new("RGB", (20, 20)).save(self.root / "photo.png")
        self.drive = dict(drive_id="test", name="Chennai", route=[[13, 80], [13.003, 80]],
                          gps_quality=.99, coverage=1, posted_limit_kmh=15, is_mock=True)
        self.box = dict(drive_id="test", frame_id="f1", detection_id="d1", latitude=13,
                        longitude=80, video_timestamp_s=0, confidence=.9, class_name="D40",
                        bbox_xyxy=[1, 2, 10, 11], evidence_path="photo.png",
                        detector_source="p2_pothole", model_version="test-v1")

    def submit(self, *items):
        result = self.client.post("inspections", json=dict(drive=self.drive, detections=items))
        result.raise_for_status()
        return self.client.get("segments").json()

    def test_repeated_pothole_and_posted_limit(self):
        other = dict(self.box, frame_id="f2", detection_id="d2", video_timestamp_s=1,
                     latitude=13.00003, detector_source="primary")
        s = self.submit(self.box, other)[0]
        self.assertEqual((s["defects"], s["observations"], s["advisory_kmh"]), (1, 2, 15))
        self.assertGreater(s["priority_score"], s["score"])
        self.assertEqual(s["contributors"][0]["observations"], ["d1", "d2"])
        self.assertEqual(self.client.get("detections/d1").json()["model_sources"], ["p2_pothole"])
        self.assertIsNone(self.client.get("segments?class_name=D40").json()[0]["advisory_kmh"])
        (self.root / "photo.png").unlink()
        self.assertIsNone(self.client.get("segments").json()[0]["advisory_kmh"])

    def test_critical_warning(self):
        s = self.submit(self.box, dict(self.box, detection_id="d2", bbox_xyxy=[12, 1, 18, 11]))[0]
        self.assertEqual((s["condition"], s["potholes"]), ("Critical", 2))
        self.assertIsNone(s["advisory_kmh"])
        self.assertIn("Avoid", s["advisory_reason"])

    def test_coverage(self):
        self.drive["segment_coverage"] = {1: {"gps_quality": .4}, 3: {"coverage": 0}}
        a, b, c, tail = self.submit(self.box)
        self.assertIsNone(a["advisory_kmh"])
        self.assertEqual(b["condition"], "No detections")
        self.assertEqual(c["condition"], "Unknown")
        self.assertTrue(tail["partial"])

    def test_real_policy_required(self):
        self.drive["is_mock"] = False
        self.assertIsNone(self.submit(self.box)[0]["advisory_kmh"])
        with patch.dict(POLICY["validated_drive_caps_kmh"], {"test": {"Poor": 12}}):
            self.assertEqual(self.client.get("segments").json()[0]["advisory_kmh"], 12)

    def test_invalid_source_and_rollback(self):
        for bad in (dict(class_name="D10"), dict(latitude=15)):
            result = self.client.post("inspections", json=dict(drive=self.drive,
                                      detections=[dict(self.box, **bad)]))
            self.assertEqual(result.status_code, 422)
            self.assertEqual(self.client.get("drives").json(), [])

    def test_gpx(self):
        points = "".join(f'<trkpt lat="13" lon="80"><time>2026-01-01T00:00:0{i}Z</time></trkpt>'
                         for i in range(2))
        path = self.root / "gps.csv"
        convert_gpx(BytesIO(f'<gpx xmlns="urn:gpx">{points}</gpx>'.encode()), path)
        self.assertEqual(len(path.read_text().splitlines()), 3)
        with self.assertRaises(ValueError):
            convert_gpx(BytesIO(b"<gpx/>"), path)
