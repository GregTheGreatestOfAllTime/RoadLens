import unittest
from importlib.util import find_spec
from io import BytesIO

from src import evaluation as ev


class EvaluationTests(unittest.TestCase):
    def test_ids_are_explicit_unique_indian_stems(self):
        self.assertEqual(ev.parse_ids('India_000001\n\n'), ['India_000001'])
        for text in ('', '# Replace this placeholder', 'placeholder', '../India_1',
                     'India_1.jpg', 'India_1\nIndia_1', 'India_1\n# placeholder'):
            with self.subTest(text=text), self.assertRaises(ValueError):
                ev.parse_ids(text)

    @unittest.skipUnless(find_spec('defusedxml'), 'needs defusedxml')
    def test_voc_reads_selected_boxes_and_rejects_bad_geometry(self):
        xml = b'''<annotation><object><name>D40</name><bndbox>
          <xmin>1</xmin><ymin>2</ymin><xmax>11</xmax><ymax>22</ymax>
          </bndbox></object><object><name>D99</name></object></annotation>'''
        self.assertEqual(ev.read_voc(BytesIO(xml)), [('D40', (1, 2, 11, 22))])
        with self.assertRaises(ValueError):
            ev.read_voc(BytesIO(xml.replace(b'11', b'0')))

    def test_confidence_order_duplicate_wrong_class_and_iou_boundary(self):
        box = (0, 0, 10, 10)
        truth = [('D40', box), ('D40', (30, 30, 40, 40))]
        predictions = [('D40', box, .6), ('D40', (0, 0, 5, 10), .9),
                       ('D10', box, .8), ('D40', (30, 30, 34, 40), .5)]
        report = ev.summarize([('India_1', truth, predictions)], .5)
        classes = report['classes']
        self.assertEqual(classes['D40'], dict(tp=1, fp=2, fn=1, precision=1/3, recall=.5))
        self.assertEqual(classes['D10']['fp'], 1)
        self.assertIsNone(classes['D10']['recall'])
        self.assertIsNone(classes['D00']['precision'])
        self.assertIn(dict(id='India_1', kind='fp', label='D40', box=box, confidence=.6),
                      report['examples'])
        self.assertIn(dict(id='India_1', kind='fn', label='D40', box=(30, 30, 40, 40)),
                      report['examples'])

    def test_matches_best_available_box_without_crossing_images(self):
        a, b = (0, 0, 10, 10), (2, 0, 12, 10)
        rows = [('India_1', [('D00', a), ('D00', b)],
                 [('D00', b, .9), ('D00', (0, 0, 6, 10), .8)]),
                ('India_2', [('D00', a)], []), ('India_3', [], [('D00', a, .9)])]
        self.assertEqual(ev.summarize(rows, .5)['classes']['D00'],
                         dict(tp=2, fp=1, fn=1, precision=2/3, recall=2/3))

    def test_synthetic_changes_are_relative_to_original(self):
        truth = [('D40', (0, 0, 10, 10))]
        original = ev.summarize([('India_1', truth, [('D40', truth[0][1], .8)])], .5)
        rain = ev.summarize([('India_1', truth, [])], .5)
        delta = ev.changes(original, rain)
        self.assertEqual(delta['D40'], {'precision': None, 'recall': -1})

    @unittest.skipUnless(find_spec('albumentations'), 'needs Albumentations 2')
    def test_weather_is_seeded_and_preserves_geometry(self):
        import numpy as np
        image = np.full((256, 256, 3), 120, dtype=np.uint8)
        transforms = ev.weather(42)
        self.assertEqual(set(transforms), {'darkness', 'fog', 'rain'})
        for name, transform in transforms.items():
            result = transform(image=image)['image']
            self.assertEqual(result.shape, image.shape)
            self.assertFalse(np.array_equal(result, image))
            np.testing.assert_array_equal(result, ev.weather(42)[name](image=image)['image'])
