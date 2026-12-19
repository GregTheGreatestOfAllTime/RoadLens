import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from src.audit import summarize
from src.evidence import SparseTracks, classify, describe, visibility
from src.segment_report import aggregate, read
from src.video_gps import load_track, match, write_csv


class Reliability(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def gps(self, latitudes):
        points = [dict(ts=100000+1000*i, lat=p, lon=77) for i, p in enumerate(latitudes)]
        path = self.root / "track.json"
        path.write_text(json.dumps({"clip": points[::-1]+points[:1]}))
        stats = {}
        times, track = load_track(path, 0, 3, 100, "clip", stats)
        self.assertEqual(stats["duplicates"], 1)
        return times, track, stats

    def test_jitter_and_isolated_spike(self):
        times, track, stats = self.gps([28.00002, 27.99998]*30)
        self.assertEqual(track[-1]["distance_m"], 0)
        self.assertEqual(stats["suppressed_steps"], 59)
        times, track, stats = self.gps([28, 28.01, 28.0001])
        self.assertEqual(times, [0, 2])
        self.assertEqual(stats["spikes"], 1)
        self.assertAlmostEqual(track[-1]["distance_m"], 11.12, places=2)
        self.assertEqual(match(1, times, track, .75, True)["gps_status"], "unmatched")
        self.assertEqual(match(1, times, track, 1, True)["gps_status"], "interpolated")

    def test_jump_and_interpolation(self):
        times, track, stats = self.gps([28, 28.01, 28.0102])
        self.assertEqual(stats["jumps"], 1)
        self.assertEqual(track[1]["leg"], 2)
        self.assertEqual(match(.5, times, track, .75, True)["gps_status"], "matched")
        point = match(1.5, times, track, .75, True, 10)
        self.assertEqual(point["segment_id"], "L002-S00002")
        self.assertAlmostEqual(point["latitude"], 28.0101)
        self.assertEqual(match(3, times, track, .75, True)["gps_status"], "unmatched")

    def test_road_and_dark_edges(self):
        img = np.full((100, 100, 3), 30, dtype=np.uint8)
        self.assertEqual(visibility(img)[0], "dark")
        mask = np.zeros((100, 100), dtype=np.uint8)
        self.assertIn("off_road", describe(img, mask, (20, 50, 90, 70))["flags"])
        self.assertIn("reflection", describe(img, None, (50, 75, 53, 99), "dark")["flags"])
        self.assertFalse(describe(img, None, (50, 75, 53, 99), "normal")["flags"])

    def detection(self, t, d, cls="D00"):
        return dict(class_name=cls, confidence=.7, score=1.4, time_s=t, distance_m=d, leg="1",
                    x1=10, x2=30, y1=40, y2=60, _patch=np.zeros((16, 16), dtype=np.uint8),
                    segment_id="L001-S00001", visibility="normal", visibility_weight=1,
                    area_fraction=.01, road_fraction=1, flags="")

    def test_sparse_matching_one_to_one_and_accounting(self):
        tracker = SparseTracks()
        a, b, c, d = [self.detection(t, 8*t) for t in (0, 1, 1, 2)]
        d["class_name"] = "D44"
        tracker.assign([a])
        tracker.assign([b, c])
        tracker.assign([d])
        rows = [a, b, c, d]
        best = classify(rows)
        self.assertEqual(len(best), 3)
        self.assertCountEqual([r["status"] for r in rows],
                              ["confirmed", "duplicate", "unverified", "unverified"])
        self.assertEqual(sum(v["surface_score"] > 0 for v in best.values()), 1)

    def test_sparse_boundaries(self):
        for t, d, leg in [(1, 21, "1"), (3, 5, "1"), (1, 5, "2"), (1, 5, "")]:
            tracker = SparseTracks()
            a, b = self.detection(0, 0), self.detection(t, d)
            b["leg"] = leg
            tracker.assign([a])
            tracker.assign([b])
            self.assertNotEqual(a["track_id"], b["track_id"])

    def test_no_stationary_or_marking_score(self):
        for cls, dist, reason in [("D40", 0, "stationary"), ("D44", 7, "repeated_in_motion")]:
            rows = [dict(self.detection(i, dist*i, cls), track_id="1") for i in range(2)]
            best = classify(rows)["1"]
            self.assertEqual(best["reason"], reason)
            self.assertEqual(best["surface_score"], 0)
        rejected = dict(self.detection(0, 0), track_id="2", flags="off_road")
        self.assertEqual(classify([rejected])["2"]["status"], "rejected")

    def test_no_rank_for_partial_sparse_or_zero_evidence(self):
        ids = [f"L001-S{i:05}" for i in range(1, 5)]
        write_csv(self.root / "segments.csv", [dict(segment_id=s) for s in ids])
        write_csv(self.root / "route.csv", [dict(leg=1, distance_m=d) for d in (0, 325)])
        write_csv(self.root / "audit.csv", [dict(segment_id=s, distance_m=i*100+j)
                  for i, s in enumerate(ids) for j in range(0, 100 if i < 2 else 25, 10)])
        summarize(self.root, {i: dict(segment_id=s, score=2, surface_score=int(i != 1))
                              for i, s in enumerate(ids)})
        rows = read(self.root / "segments.csv")
        self.assertEqual([r["priority_rank"] for r in rows], ["1", "", "", ""])
        self.assertEqual([r["evidence"] for r in rows],
                         ["eligible", "insufficient_evidence", "sparse_coverage", "partial"])

    def test_wrong_image_content(self):
        with self.assertRaisesRegex(ValueError, "content mismatch"):
            aggregate([dict(frame_id="a", image_sha256="x")],
                      [dict(image_id="a", image_sha256="y")])


    def test_unreviewed_crops_cannot_enter_training(self):
        from src.refine import ROOT, reviewed_boxes
        path = ROOT / "results/reliability/review_candidates.csv"
        with self.assertRaises(ValueError):
            reviewed_boxes(path)
        rows = read(path)
        rows[0].update(reviewer_label="verified_background", reviewer_notes="test fixture")
        copy = self.root / "review.csv"
        write_csv(copy, rows)
        self.assertEqual(len(reviewed_boxes(copy)), 1)
        rows[0]["source_frame"] = "unknown.jpg"
        write_csv(copy, rows)
        with self.assertRaises(ValueError):
            reviewed_boxes(copy)

    def test_recorded_route_totals(self):
        from src.audit import ROOT
        rows = read(ROOT / "results/reliability/india.csv")
        self.assertEqual(sum(int(r["frames"]) for r in rows), 420)
        self.assertEqual(sum(int(r["matched"]) for r in rows), 418)
        for row in rows:
            self.assertEqual(row["boxes"], row["baseline_boxes"])
            self.assertEqual(int(row["boxes"]), sum(int(row[c]) for c in
                             ("confirmed", "unverified", "duplicate", "rejected")))
            self.assertLessEqual(int(row["prioritized"]), int(row["surface_tracks"]))
