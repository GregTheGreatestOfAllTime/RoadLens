import csv
import importlib.util
import json
import unittest

import numpy as np

from src.weather import CONDITIONS, NAMES, OUTPUT, ROOT, degrade, yolo_labels


class WeatherChecks(unittest.TestCase):
    def test_splits(self):
        parts = [(ROOT / f"data/splits/{name}.txt").read_text().splitlines()
                 for name in ("train", "val", "test")]
        self.assertEqual(list(map(len, parts)), [2920, 373, 371])
        self.assertEqual(len(set().union(*parts)), 3664)
        with (ROOT / "results/image_damage_scores.csv").open() as f:
            self.assertEqual(set(parts[2]), {r["image_id"] for r in csv.DictReader(f)})

    def test_box_conversion(self):
        xml = """<annotation><size><width>200</width><height>100</height></size>
        <object><name>D40</name><bndbox><xmin>50</xmin><xmax>150</xmax>
        <ymin>0</ymin><ymax>80</ymax></bndbox></object></annotation>"""
        self.assertEqual(yolo_labels(xml), ["4 0.500000 0.400000 0.500000 0.800000"])

    @unittest.skipUnless(importlib.util.find_spec("albumentations"), "optional weather dependencies")
    def test_transforms_are_repeatable_and_preserve_geometry(self):
        frame = np.random.default_rng(42).integers(0, 256, (240, 320, 3), dtype=np.uint8)
        for condition in CONDITIONS[1:]:
            result = degrade(frame.copy(), condition, 42)
            self.assertEqual(frame.shape, result.shape)
            self.assertFalse(np.array_equal(frame, result))
            np.testing.assert_array_equal(result, degrade(frame.copy(), condition, 42))

    def test_published_results(self):
        with (OUTPUT / "summary.csv").open() as f:
            summary = list(csv.DictReader(f))
        with (OUTPUT / "by_class.csv").open() as f:
            breakdown = list(csv.DictReader(f))
        baseline = json.loads((ROOT / "results/validation_summary.json").read_text())
        self.assertEqual([r["condition"] for r in summary], list(CONDITIONS))
        for metric in ("precision", "recall", "mAP50", "mAP50_95"):
            self.assertAlmostEqual(float(summary[0][metric]), baseline[metric], places=5)
        for row in summary:
            rows = [r for r in breakdown if r["condition"] == row["condition"]]
            self.assertEqual(int(row["images"]), 373)
            self.assertEqual([r["label"] for r in rows], NAMES)
            self.assertEqual(sum(int(r["instances"]) for r in rows), 779)
            for metric in ("mAP50", "mAP50_95"):
                self.assertAlmostEqual(np.mean([float(r[metric]) for r in rows]), float(row[metric]))
            delta = 100 * (float(row["mAP50"]) - float(summary[0]["mAP50"]))
            self.assertAlmostEqual(float(row["delta_mAP50_pp"]), delta)

    def test_dashboard_weather_view(self):
        from streamlit.testing.v1 import AppTest

        app = AppTest.from_file(str(ROOT / "app.py"), default_timeout=60).run()
        self.assertFalse(app.exception)
        app.toggle[0].set_value(True).run()
        self.assertFalse(app.exception)
        self.assertEqual(len(app.metric), 4)
        self.assertEqual(app.metric[0].value, "42.50%")
        self.assertEqual(len(app.dataframe), 2)
        app.toggle[0].set_value(False).run()
        self.assertFalse(app.exception)
        self.assertIn("Upload files", app.radio[0].options)
