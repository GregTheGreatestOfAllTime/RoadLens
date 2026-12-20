import csv
from io import BytesIO
import unittest
from xml.etree import ElementTree
from zipfile import ZipFile

from src.inspections.reports import inspection_workbook, report_rows, summary_csv


class InspectionReportTests(unittest.TestCase):
    def setUp(self):
        self.drives = [{"drive_id": "a", "name": "Faridabad"}]
        self.segment = dict(drive_id="a", segment_id="a-S00001", is_mock=False,
                            start_m=0, end_m=100, route=[[28.4, 77.35]], rank=1,
                            condition="Critical", priority="Urgent", priority_score=8.2,
                            observations=2, defects=1, potholes=1, coverage=.9,
                            gps_quality=1, partial=False, sufficient=True,
                            advisory_kmh=None, posted_limit_kmh=None,
                            advisory_reason="Avoid this section", advisory_notice="Provisional",
                            status="Damage detected", contributors=[
                                dict(class_name="D40", confidence=.86, points=4.3, evidence=True,
                                     detection_id="d1", observations=["d1", "d2"])])

    def test_flat_summary_and_repeat_sightings(self):
        summary, details = report_rows([self.segment], self.drives)
        rows = list(csv.DictReader(summary_csv(summary).decode("utf-8-sig").splitlines()))
        self.assertEqual(len(rows), 1)
        self.assertNotIn("contributors", rows[0])
        self.assertEqual(rows[0]["Section (m)"], "0–100")
        self.assertEqual(rows[0]["Coverage"], "90.0%")
        self.assertEqual(rows[0]["Advisory (km/h)"], "Unavailable")
        self.assertEqual(details[0][3], "Pothole")
        self.assertEqual(details[0][7], 2)
        self.assertEqual(details[0][-1], "d2")

    def test_excel_layout_and_safe_names(self):
        self.drives[0]["name"] = "=1+1"
        summary, details = report_rows([self.segment], self.drives)
        self.assertIn(b"'=1+1", summary_csv(summary))
        with ZipFile(BytesIO(inspection_workbook(summary, details))) as package:
            for index in (1, 2):
                root = ElementTree.fromstring(package.read(f"xl/worksheets/sheet{index}.xml"))
                self.assertIsNone(root.find(".//{*}f"))
                self.assertIsNotNone(root.find(".//{*}autoFilter"))
                self.assertEqual(root.find(".//{*}pane").get("state"), "frozen")

    def test_no_detections_and_unknown_gps(self):
        self.segment.update(is_mock=True, contributors=[], rank=None, gps_quality=None,
                            coverage=None, observations=0, defects=0, potholes=0)
        summary, details = report_rows([self.segment], self.drives)
        self.assertIn("Simulation", summary[0][1])
        self.assertEqual(details, [])
        with ZipFile(BytesIO(inspection_workbook(summary, details))) as package:
            self.assertIn(b"No scored defects", package.read("xl/sharedStrings.xml"))
