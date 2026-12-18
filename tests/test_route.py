import unittest

from src.route import analyze, read_gps


def sighting(track, timestamp, label='D00', confidence=1.0, **extra):
    return dict(track=track, timestamp=timestamp, label=label,
                confidence=confidence, box=[0, 1, 2, 3], **extra)


class RouteTests(unittest.TestCase):
    def test_csv_keeps_seconds(self):
        data = b'timestamp,lat,lon\n8.5,10,-20\n9,11,-21\n'
        self.assertEqual(read_gps(data), [(8.5, 10, -20), (9, 11, -21)])

    def test_gpx_relative_seconds(self):
        data = b'''<gpx xmlns="http://www.topografix.com/GPX/1/1"><trk><trkseg>
          <trkpt lat="10" lon="20"><time>2025-01-01T23:59:59Z</time></trkpt>
          <trkpt lat="11" lon="21"><time>2025-01-02T00:00:00.5Z</time></trkpt>
        </trkseg></trk></gpx>'''
        self.assertEqual(read_gps(data), [(0, 10, 20), (1.5, 11, 21)])

    def test_best_frame_interpolated_once_with_evidence(self):
        best = sighting(7, 1.5, confidence=.9, evidence={'frame': 12})
        gps = [(0, 0, 0), (3, .001, .001)]
        rows, defects = analyze(gps, [0, 1.5, 3], [best, sighting(7, 3, confidence=.6)])
        self.assertEqual(len(defects), 1)
        defect = defects[0]
        self.assertNotIn('segment', best)
        self.assertEqual({k: defect[k] for k in best}, best)
        self.assertAlmostEqual(defect['lat'], .0005)
        self.assertAlmostEqual(defect['lon'], .0005)
        self.assertEqual(defect['segment'], rows[0]['segment'])
        self.assertEqual([r['count'] for r in rows], [1, 0])

    def test_distance_follows_turns_and_retains_zero_counts(self):
        rows, _ = analyze([(0, 0, 0), (1, .001, 0), (2, 0, 0)], [0, 1, 2], [])
        self.assertEqual(len(rows), 3)
        self.assertEqual(len({r['segment'] for r in rows}), 3)
        self.assertAlmostEqual(rows[0]['length_m'], 100)
        self.assertAlmostEqual(rows[2]['length_m'], 22.39, places=1)
        self.assertEqual(rows[0]['path'][-1], rows[1]['path'][0])
        self.assertIn((.001, 0), rows[1]['path'])
        self.assertEqual([r['count'] for r in rows], [0, 0, 0])
        self.assertEqual([r['rank'] for r in rows], [1, 1, None])

    def test_gap_splits_path_and_keeps_unmapped_winner(self):
        gps = [(0, 0, 0), (1, 0, .0005), (5, 1, 1), (6, 1, 1.0005)]
        rows, defects = analyze(gps, list(range(7)), [
            sighting(1, 0, confidence=.5), sighting(1, 3), sighting(2, 5)])
        self.assertEqual(len(rows), 2)
        self.assertLess(sum(r['length_m'] for r in rows), 112)
        self.assertTrue(all(r['coverage'] == 'incomplete' and r['rank'] is None for r in rows))
        gap, exact = defects
        self.assertTrue(gap['gps_gap'])
        for key in ('lat', 'lon', 'segment'):
            self.assertIsNone(gap[key])
        self.assertEqual(exact['segment'], rows[1]['segment'])
        self.assertFalse(exact['gps_gap'])

    def test_no_extrapolation(self):
        for gps in ([], [(0, 0, 0), (1, 0, .001)]):
            _, defects = analyze(gps, [2], [sighting(1, 2)])
            self.assertIsNone(defects[0]['segment'])
            self.assertIsNone(defects[0]['lat'])

    def test_missing_frames_exclude_full_length_segment(self):
        gps = [(0, 0, 0), (2, 0, .00045), (4, 0, .0009)]
        rows, _ = analyze(gps, [0, 4], [sighting(1, 0)])
        self.assertEqual(rows[0]['coverage'], 'incomplete')
        self.assertIsNone(rows[0]['rank'])
        self.assertIsNone(rows[0]['weighted_rank'])

    def test_weighted_priority_changes_and_lane_marks_are_separate(self):
        gps = [(0, 0, 0), (3, 0, .0027)]
        rows, _ = analyze(gps, [0, .2, .4, 1.2, 2.5, 3], [
            sighting(1, .2, 'D01'), sighting(2, .4, 'D01'),
            sighting(3, 1.2, 'D40', .8), sighting(4, 2.5, 'D44')])
        self.assertEqual([r['count'] for r in rows[:3]], [2, 1, 0])
        self.assertEqual([r['rank'] for r in rows[:3]], [1, 2, 3])
        self.assertEqual([r['weighted_score'] for r in rows[:3]], [2, 4, 0])
        self.assertEqual([r['weighted_rank'] for r in rows[:3]], [2, 1, 3])
        self.assertEqual(rows[2]['class_counts']['D44'], 1)
        self.assertEqual(rows[2]['class_counts']['D40'], 0)
        self.assertEqual(rows[2]['coverage'], 'complete')
