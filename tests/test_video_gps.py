import tempfile
import unittest
from pathlib import Path

import av
from PIL import Image

from examples.india_drives import unique_fixes

from src.segment_report import aggregate, read, report
from src.video_gps import extract, load_track, match, timestamp, write_csv


class VideoGPS(unittest.TestCase):
    def test_sample_gps_duplicates(self):
        fix = dict(ts=1000, lat=29.36, lon=76.95)
        following = dict(fix, ts=2000)
        self.assertEqual(unique_fixes([fix, fix.copy(), following]), [fix, following])
        with self.assertRaises(ValueError):
            unique_fixes([fix, dict(fix, lon=77)])

    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.gps = self.root / "gps.csv"

    def track(self, rows):
        self.gps.write_text("timestamp,latitude,longitude\n" + rows)

    def test_gps_clock_and_gaps(self):
        self.track("2026-12-18T05:30:02+05:30,0.001,0\n"
                   "2026-12-18T00:00:00Z,0,0\n"
                   "2026-12-18T00:00:01Z,,0\n"
                   "2026-12-18T00:00:09Z,0.01,0\n")
        times, fixes = load_track(self.gps, timestamp("2026-12-18T00:00:00Z"), 3, 100)
        self.assertEqual(times, [0, 2, 9])
        self.assertEqual(match(1, times, fixes, 1)["latitude"], 0)
        self.assertEqual(match(1.8, times, fixes, .2)["segment_id"], "L001-S00002")
        self.assertEqual(match(5, times, fixes, .75)["segment_id"], "")
        self.assertEqual(fixes[-1]["segment_id"], "L002-S00001")
        self.assertAlmostEqual(fixes[1]["distance_m"], 111.195, places=2)

    def test_invalid_and_conflicting_fixes(self):
        for data in ["1,nan,4\n2,92,181\n", "1,0,0\n1,1,1\n"]:
            self.track(data)
            with self.assertRaises(ValueError):
                load_track(self.gps, 0, 3, 100)

    def test_video_to_map(self):
        path = self.root / "clip.mp4"
        with av.open(str(path), "w") as video:
            stream = video.add_stream("mpeg4", rate=10)
            stream.width = stream.height = 64
            for pts in [10, 12, 16, 20, 25, 30]:
                frame = av.VideoFrame.from_image(Image.new("RGB", (64, 64)))
                frame.pts = pts
                video.mux(stream.encode(frame))
            video.mux(stream.encode())
        self.track("10.1,0,0\n10.6,0.0001,0\n11.5,0.001,0\n12,0.0012,0\n")
        extract(path, self.gps, self.root, interval=.5, start=10, tolerance=.15)
        frames = read(self.root / "frames.csv")
        self.assertEqual([float(f["video_timestamp_s"]) for f in frames], [0, .6, 1, 1.5, 2])
        self.assertEqual(frames[2]["latitude"], "")
        self.assertEqual(len(list((self.root / "frames").glob("*.jpg"))), 5)
        scores = [dict(image_id=f["frame_id"], damage_score=v, D40_count=int(v > 0),
                       total_detections=int(v > 0)) for f, v in zip(frames, [2, 0, 5, 3, 4])]
        write_csv(self.root / "scores.csv", scores[::-1])
        report(self.root, synthetic=True)
        audit = read(self.root / "audit.csv")
        self.assertEqual(audit[2]["segment_damage_score"], "")
        self.assertEqual(audit[2]["detected_classes"], "D40")
        self.assertEqual(audit[0]["segment_damage_score"], "1.0")
        ranked = read(self.root / "segments.csv")
        self.assertEqual(ranked[0]["segment_id"], "L001-S00002")
        self.assertEqual(ranked[0]["segment_damage_score"], "3.5")
        self.assertEqual((self.root / "map.html").read_text(encoding="utf8").count("L.circleMarker("), 3)
        with self.assertRaises(ValueError):
            aggregate(frames, scores[:-1])
        with self.assertRaises(ValueError):
            aggregate(frames, scores[:-1] + [scores[0]])


if __name__ == "__main__":
    unittest.main()
