import io
import tempfile
import unittest
from unittest.mock import patch
from pathlib import Path

import cv2
import numpy as np
from streamlit.testing.v1 import AppTest

from src.pipeline import demo, image_frames, inspect_route, video_frames
from src.route import analyze


class PipelineTest(unittest.TestCase):
    def test_synthetic_route(self):
        rows, defects = demo()
        self.assertEqual(sorted(r['count'] for r in rows if r['rank']), [0, 1, 2])
        self.assertEqual(sum(d['segment'] is None for d in defects), 1)
        for d in defects:
            self.assertTrue(d['evidence'].startswith(b'\xff\xd8'))
        app = AppTest.from_file(str(Path(__file__).resolve().parents[1] / 'app.py')).run(timeout=30)
        self.assertFalse(app.exception)
        self.assertIn('Synthetic', app.title[0].value)

    def test_image_order_and_duplicates(self):
        uploads = []
        for name in ['10.jpg', '2.jpg']:
            data = io.BytesIO(cv2.imencode('.jpg', np.zeros((20, 30, 3), np.uint8))[1])
            data.name = name
            uploads.append(data)
        self.assertEqual([t for t, _ in image_frames(uploads)], [2, 10])
        with self.assertRaises(ValueError):
            list(image_frames(uploads * 2))

    def test_video_checkpoint_smoke(self):
        with tempfile.TemporaryDirectory() as folder:
            path = str(Path(folder) / 'clip.avi')
            writer = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*'MJPG'), 2, (320, 240))
            for _ in range(3):
                writer.write(np.zeros((240, 320, 3), np.uint8))
            writer.release()
            frames = list(video_frames(path))
            self.assertEqual([t for t, _ in frames], [0, .5, 1])
            rows, defects = inspect_route(frames, [(0, 0, 0), (1, 0, .0002)], lambda n: None)
            self.assertFalse(defects)
            self.assertEqual(rows[0]['lane'], 'unassessed')
            app = AppTest.from_file(str(Path(__file__).resolve().parents[1] / 'app.py')).run(timeout=30)
            app.file_uploader(key='video').upload('clip.avi', Path(path).read_bytes(), 'video/avi')
            app.file_uploader(key='gps').upload('route.csv', b'timestamp,lat,lon\n0,0,0\n1,0,.0002', 'text/csv')
            app.button(key='inspect').click().run(timeout=30)
            self.assertFalse(app.exception or app.error)
            self.assertIn('Uploaded', app.title[0].value)
            self.assertAlmostEqual(app.dataframe[0].value.length_m.iloc[0], 22.24, places=2)

    def test_invalid_gps(self):
        for point in [(0, 0, 0), (1, 91, 0), (1, 0, float('nan')), (1, 30, 50)]:
            with self.assertRaises(ValueError):
                analyze([(0, 0, 0), point], [0, 1], [])

    def test_bytetrack_links_boxes_and_resets_after_gap(self):
        import torch
        from ultralytics.engine.results import Results
        from ultralytics.models.yolo.detect.predict import DetectionPredictor

        frame = np.zeros((240, 320, 3), np.uint8)
        times = [0, 1, 2, 8]
        boxes = [Results(frame, 'sample', {4: 'D40'},
                         boxes=torch.tensor([[40., 50., 100., 140., score, 4.]]))
                 for score in [.6, .9, .7, .75]]
        with patch.object(DetectionPredictor, 'postprocess', side_effect=[[r] for r in boxes]):
            rows, defects = inspect_route([(t, frame) for t in times],
                                          [(t, 0, .0001*t) for t in times], lambda n: None)
        self.assertEqual([d['timestamp'] for d in defects], [1, 8])
        self.assertEqual([d['sightings'] for d in defects], [3, 1])
        self.assertEqual([r['count'] for r in rows], [1, 1])
