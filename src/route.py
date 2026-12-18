import csv
import io
import json
import math
from defusedxml import ElementTree as ET
from bisect import bisect_right
from datetime import datetime
from pathlib import Path


MAX_GAP = 3.0
WEIGHTS = json.loads((Path(__file__).resolve().parents[1] / 'configs' / 'class_weights.json')
                     .read_text(encoding='utf-8'))


def read_gps(data: bytes) -> list[tuple[float, float, float]]:
    text = data.decode('utf-8-sig').strip()
    if not text.startswith('<'):
        rows = csv.DictReader(io.StringIO(text))
        return [(float(r['timestamp']), float(r['lat']), float(r['lon'])) for r in rows]

    points = []
    for point in ET.fromstring(text).iterfind('.//{*}trkpt'):
        stamp = point.findtext('{*}time')
        if not stamp:
            raise ValueError('GPX track point requires a time')
        time = datetime.fromisoformat(stamp.strip().replace('Z', '+00:00'))
        if not points:
            origin = time
        points.append(((time - origin).total_seconds(), float(point.attrib['lat']),
                       float(point.attrib['lon'])))
    return points


def _distance(a, b):
    lat1, lat2 = math.radians(a[1]), math.radians(b[1])
    dlon = math.radians(b[2] - a[2])
    h = (math.sin((lat2 - lat1) / 2) ** 2
         + math.cos(lat1) * math.cos(lat2) * math.sin(dlon / 2) ** 2)
    return 12_742_000 * math.asin(math.sqrt(min(h, 1)))


def _interpolate(a, b, fraction):
    return tuple(x + fraction * (y - x) for x, y in zip(a, b))


def _paths(gps):
    if not gps:
        return
    path = [gps[0]]
    length = 0.0
    for point in gps[1:]:
        previous = path[-1]
        if point[0] - previous[0] > MAX_GAP:
            yield path, length
            path = [point]
            length = 0.0
            continue

        distance = _distance(previous, point)
        while length + distance > 100:
            remaining = 100 - length
            boundary = _interpolate(previous, point, remaining / distance)
            yield path + [boundary], 100.0
            path = [boundary]
            previous = boundary
            distance -= remaining
            length = 0.0
        path.append(point)
        length += distance
    yield path, length


def _covered(times, start, end):
    first = bisect_right(times, start) - 1
    if first < 0 or times[-1] < end:
        return False
    while times[first] < end:
        if times[first + 1] - times[first] > MAX_GAP:
            return False
        first += 1
    return True


def _position(gps, timestamps, time):
    i = bisect_right(timestamps, time) - 1
    if i < 0:
        return None
    if timestamps[i] == time:
        return gps[i][1:]
    if i + 1 == len(gps):
        return None
    duration = timestamps[i + 1] - timestamps[i]
    if duration > MAX_GAP:
        return None
    return _interpolate(gps[i], gps[i + 1], (time - timestamps[i]) / duration)[1:]


def validate_gps(gps):
    previous = None
    for point in gps:
        t, lat, lon = point
        if not math.isfinite(t) or not -90 <= lat <= 90 or not -180 <= lon <= 180:
            raise ValueError('Invalid GPS timestamp or coordinate')
        if previous:
            dt = t - previous[0]
            if dt <= 0:
                raise ValueError('GPS timestamps must increase strictly')
            if dt <= MAX_GAP and _distance(previous, point) > 120 * dt + 10:
                raise ValueError(f'Implausible GPS jump at {t:g} seconds')
        previous = point


def analyze(gps, times, detections, observations=()) -> tuple[list[dict], list[dict]]:
    validate_gps(gps)
    timestamps = [p[0] for p in gps]
    times = sorted(times)
    segments = []
    starts = []
    for path, length in _paths(gps):
        start, end = path[0][0], path[-1][0]
        starts.append(start)
        complete = length >= 95 and _covered(times, start, end)
        segments.append({
            'segment': len(segments) + 1, 'length_m': length,
            'coverage': 'complete' if complete else 'incomplete',
            'path': [point[1:] for point in path],
            'class_counts': dict.fromkeys(WEIGHTS, 0),
            'count': 0, 'rank': None, 'weighted_score': 0.0, 'weighted_rank': None,
        })

    best = {}
    sightings = {}
    for detection in detections:
        track = detection['track']
        sightings[track] = sightings.get(track, 0) + detection.get('sightings', 1)
        if track not in best or detection['confidence'] > best[track]['confidence']:
            best[track] = detection

    defects = []
    for detection in best.values():
        time = detection['timestamp']
        position = _position(gps, timestamps, time)
        defect = dict(detection, sightings=sightings[detection['track']], segment=None,
                      lat=None, lon=None, gps_gap=position is None)
        defects.append(defect)
        if position is None:
            continue
        row = segments[bisect_right(starts, time) - 1]
        defect.update(segment=row['segment'], lat=position[0], lon=position[1])
        label = detection['label']
        counts = row['class_counts']
        counts[label] = counts.get(label, 0) + 1
        if label != 'D44':
            row['count'] += 1
            row['weighted_score'] += WEIGHTS.get(label, 1) * detection['confidence']

    samples = [[] for _ in segments]
    for time, measurement in observations:
        if _position(gps, timestamps, time) is not None:
            samples[bisect_right(starts, time) - 1].append(measurement)
    for row, sample in zip(segments, samples):
        row['lane'] = 'unassessed'
        if sample:
            continuity, contrast = (sum(values) / len(sample) for values in zip(*sample))
            row['lane'] = f'{continuity:.0%} continuity, {contrast:.0%} contrast ({len(sample)} frames)'

    eligible = [row for row in segments if row['coverage'] == 'complete']
    for metric, rank in [('count', 'rank'), ('weighted_score', 'weighted_rank')]:
        scores = sorted({row[metric] for row in eligible}, reverse=True)
        ranks = {score: i for i, score in enumerate(scores, 1)}
        for row in eligible:
            row[rank] = ranks[row[metric]]
    return segments, defects
