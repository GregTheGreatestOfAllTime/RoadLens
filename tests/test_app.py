import io
import unittest
from pathlib import Path
from unittest.mock import patch

from PIL import Image
from streamlit.testing.v1 import AppTest

from src.route import analyze


ROOT = Path(__file__).resolve().parents[1]


def sample_route():
    jpeg = io.BytesIO()
    Image.new('RGB', (32, 32)).save(jpeg, 'JPEG')
    detections = [dict(track=i, timestamp=t, label='D40', confidence=0.85,
                       box=[1, 2, 20, 21], evidence=jpeg.getvalue())
                  for i, t in enumerate([0.5, 1.2, 1.6, 8], 1)]
    segments, defects = analyze([(0, 0, 0), (2, 0, 0.002)], [0, 1, 2], detections)
    for row in segments:
        row['lane'] = 'Unknown'
    return segments, defects


class RoadLensTest(unittest.TestCase):
    def setUp(self):
        self.app = AppTest.from_file(str(ROOT / 'app.py'), default_timeout=30)

    def test_default_demo(self):
        app = self.app.run()
        self.assertFalse(app.exception)
        self.assertIn('Synthetic route', app.title[0].value)
        self.assertTrue(app.dataframe[0].value.shape[0])
        self.assertEqual(bool(app.checkbox), (ROOT / 'models/yolop.torchscript').is_file())

    @patch('src.pipeline.demo', side_effect=sample_route)
    def test_ranked_selection_changes_map_and_evidence(self, demo):
        with patch('streamlit_folium.st_folium') as render:
            app = self.app.run()
            self.assertFalse(app.exception)
            self.assertEqual(app.dataframe[0].value['segment'].tolist(), [2, 1, 3])
            self.assertIn('Selected segment 2', render.call_args.args[0].get_root().render())
            app.selectbox(key='segment').select_index(1).run()
            self.assertFalse(app.exception)
            self.assertIn('Selected segment 1', render.call_args.args[0].get_root().render())
            captions = ' '.join(c.value for c in app.caption)
            self.assertIn('Track 1', captions)
            self.assertNotIn('Track 2', captions)
            self.assertIn('Track 4', captions)
            self.assertEqual(sum(b.label.endswith('CSV') for b in app.get('download_button')), 3)
            demo.assert_called_once()

    @unittest.skipUnless(hasattr(AppTest, 'file_uploader'), 'Requires AppTest uploads')
    @patch('src.pipeline.inspect_route', side_effect=lambda *args, **kwargs: sample_route())
    @patch('src.pipeline.image_frames')
    def test_image_sequence_and_invalid_gps_keep_last_result(self, frames, inspect):
        app = self.app.run()
        app.radio[0].set_value('Image sequence').run()
        app.file_uploader[0].upload('1.25.jpg', b'image', 'image/jpeg')
        app.file_uploader(key='gps').upload('track.csv', b'timestamp,lat,lon\n1,10,20', 'text/csv')
        app.button(key='inspect').click().run()
        self.assertFalse(app.exception or app.error)
        self.assertEqual([f.name for f in frames.call_args.args[0]], ['1.25.jpg'])
        app.file_uploader(key='gps').upload('empty.csv', b'', 'text/csv')
        app.button(key='inspect').click().run()
        self.assertTrue(app.error)
        self.assertIn('Uploaded route', app.title[0].value)
        inspect.assert_called_once()

    @unittest.skipUnless(hasattr(AppTest, 'file_uploader'), 'Requires AppTest uploads')
    @patch('src.pipeline.inspect_route')
    @patch('src.pipeline.video_frames', side_effect=lambda path: Path(path))
    def test_video_offset_cleanup_and_rerun(self, video, inspect):
        def process(path, gps, progress, lanes):
            self.assertEqual(path.read_bytes(), b'clip')
            self.assertEqual(gps, [(1.5, 10, 20), (2.5, 10, 20)])
            self.assertFalse(lanes)
            progress(7)
            return [], []

        inspect.side_effect = process
        app = self.app.run()
        app.file_uploader(key='video').upload('road.mp4', b'clip', 'video/mp4')
        app.file_uploader(key='gps').upload('route.csv', b'timestamp,lat,lon\n0,10,20\n1,10,20', 'text/csv')
        app.number_input[0].set_value(1.5)
        app.button(key='inspect').click().run()
        self.assertFalse(app.exception or app.error)
        self.assertFalse(Path(video.call_args.args[0]).exists())
        app.run()
        self.assertIn('Uploaded route', app.title[0].value)
        inspect.assert_called_once()
