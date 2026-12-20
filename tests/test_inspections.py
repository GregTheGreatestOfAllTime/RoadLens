import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from fastapi.testclient import TestClient

from examples.inspection_demo import seed
from src.inspections.api import create_app
from src.inspections.domain import CLASSES, ROOT


class InspectionTests(unittest.TestCase):
    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.path = self.root / "db.sqlite3"
        self.api = create_app(self.path, self.root / "evidence")
        self.client = TestClient(self.api, base_url="http://testserver/api/v1/")
        sample = json.loads((ROOT / "examples/inspection_mock.json").read_text(encoding="utf8"))
        self.drive = sample["drives"][0]
        self.box = sample["detections"][0]

    def test_sample_dashboard(self):
        for _ in range(2):
            seed(self.api, self.root / "evidence")
        stats = self.client.get("stats").json()
        self.assertEqual((stats["drives"], stats["observations"], stats["segments"]), (2, 20, 14))
        self.assertEqual(set(stats["by_class"]), set(CLASSES))
        self.assertTrue(all(stats["by_class"].values()))
        filters = dict(drive_id="marina", class_name="D40")
        subset = self.client.get("detections", params=filters).json()
        self.assertEqual(len(subset), 2)
        self.assertTrue(all(d["class_name"] == "D40" and d["drive_id"] == "marina" for d in subset))
        self.assertEqual(self.client.get("stats", params=filters).json()["observations"], 2)
        segment = self.client.get("segments", params=filters).json()[0]
        self.assertEqual(segment["rank"], 1)
        self.assertAlmostEqual(segment["score"], 4.7)
        detail = self.client.get("segments/" + segment["segment_id"], params=filters).json()
        self.assertEqual(detail["detections"], subset[:1])
        result = self.client.get("detections/marina-01/evidence")
        self.assertEqual(result.headers["content-type"], "image/png")
        self.assertTrue(result.content.startswith(b"\x89PNG"))

    def test_boundaries_duplicates_and_persistence(self):
        self.assertEqual(self.client.post("drives", json=self.drive).status_code, 201)
        self.assertEqual(self.client.post("drives", json=self.drive).status_code, 409)
        segments = self.client.get("segments").json()
        self.assertTrue(segments[-1]["partial"])
        self.assertTrue(all(s["rank"] is None for s in segments))
        for s in segments[:-1]:
            self.assertAlmostEqual(s["end_m"]-s["start_m"], 100)
        lat, lon = segments[1]["route"][0]
        boundary = dict(self.box, latitude=lat, longitude=lon, detection_id="edge", confidence=.99)
        response = self.client.post("detections", json=[self.box, boundary])
        self.assertEqual(response.status_code, 201)
        self.assertEqual(response.json()[1]["segment_id"], segments[1]["segment_id"])
        stats = self.client.get("stats").json()
        self.assertEqual((stats["observations"], stats["defects"]), (2, 1))
        self.assertEqual(self.client.get("segments").json()[0]["score"], 4.95)
        reopened = TestClient(create_app(self.path, self.root/"evidence"))
        self.assertEqual(reopened.get("/api/v1/detections/edge").json()["bbox_xyxy"], self.box["bbox_xyxy"])
        self.assertEqual(self.client.get("detections/edge/evidence").status_code, 404)

    def test_invalid_detection_and_rollback(self):
        self.assertEqual(self.client.post("detections", json=self.box).status_code, 404)
        self.client.post("drives", json=self.drive).raise_for_status()
        for bad in [dict(confidence=2), dict(class_name="D50"), dict(class_id=0),
                    dict(bbox_xyxy=[1, 1, 0, 0]), dict(latitude=19), dict(distance_m=5000),
                    dict(evidence_path="../a.png"), dict(evidence_path="C:/secret.jpg")]:
            self.assertEqual(self.client.post("detections", json=dict(self.box, **bad)).status_code, 422)
        self.assertEqual(self.client.post("detections", json=[self.box, self.box]).status_code, 409)
        self.assertEqual(self.client.get("detections").json(), [])
        self.assertEqual(self.client.get("detections/unknown").status_code, 404)
        self.assertEqual(self.client.get("segments/unknown").status_code, 404)
        self.assertEqual(self.client.post("detections", json=self.box).status_code, 201)
        self.assertEqual(self.client.get("detections/marina-01").json()["class_id"], CLASSES["D40"])

    def test_dashboard_filters_and_marker_selection(self):
        from unittest.mock import patch
        from streamlit.testing.v1 import AppTest

        seed(self.api, self.root / "evidence")

        def local_get(url, params=None, timeout=None):
            query = {k: v for k, v in (params or {}).items() if v is not None}
            return self.client.get(url.split("/api/v1/")[1], params=query)

        with patch.dict("os.environ", ROADLENS_DASHBOARD="1"), \
                patch("src.inspections.dashboard.requests.get", side_effect=local_get), \
                patch("src.inspections.dashboard.st_folium", return_value={}) as event:
            page = AppTest.from_file(str(ROOT / "app.py"), default_timeout=30).run()
            self.assertFalse(page.exception)
            self.assertEqual(page.metric[1].value, "20")
            page.sidebar.selectbox[0].set_value("marina").run()
            self.assertEqual(page.metric[1].value, "10")
            page.sidebar.selectbox[1].set_value("D40").run()
            self.assertEqual(page.metric[1].value, "2")
            event.return_value = {"last_object_clicked_tooltip": "marina-07 · D40 · 89%",
                                  "last_object_clicked_count": 1}
            page.run()
            self.assertFalse(page.exception)
            self.assertTrue(page.get("image"))
            self.assertEqual(page.main.selectbox[0].value, "marina-07")
            self.assertEqual(page.metric[4].value, "89.0%")
            for view in ("Condition map", "Segments", "Reports", "Inspect drive"):
                page.sidebar.radio[0].set_value(view).run()
                self.assertFalse(page.exception, view)
                if view == "Reports":
                    self.assertTrue(page.get("download_button"))
