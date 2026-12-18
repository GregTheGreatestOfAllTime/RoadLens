import json
import math
from pathlib import Path

import cv2
import numpy as np

from .lane_quality import load_lane_model
from .route import MAX_GAP, analyze, validate_gps


ROOT = Path(__file__).resolve().parents[1]


def image_frames(files):
    previous = -math.inf
    for file in sorted(files, key=lambda f: float(Path(f.name).stem)):
        timestamp = float(Path(file.name).stem)
        if not math.isfinite(timestamp) or timestamp <= previous:
            raise ValueError('Each image needs a unique, finite timestamp in seconds')
        frame = cv2.imdecode(np.frombuffer(file.getbuffer(), np.uint8), cv2.IMREAD_COLOR)
        if frame is None:
            raise ValueError(f'Cannot decode {file.name}')
        yield timestamp, frame
        previous = timestamp


def video_frames(path):
    capture = cv2.VideoCapture(path)
    try:
        fps = capture.get(cv2.CAP_PROP_FPS)
        previous = -math.inf
        index = 0
        while True:
            ok, frame = capture.read()
            if not ok:
                break
            timestamp = capture.get(cv2.CAP_PROP_POS_MSEC) / 1000
            if not math.isfinite(timestamp) or timestamp <= previous:
                if not fps > 0 or index / fps <= previous:
                    raise ValueError('Video has no usable timestamps')
                timestamp = index / fps
            yield timestamp, frame
            previous = timestamp
            index += 1
    finally:
        capture.release()


def evidence(frame, box, label):
    image = frame.copy()
    x, y, right, bottom = box
    cv2.rectangle(image, (x, y), (right, bottom), (0, 190, 255), 3)
    cv2.putText(image, label, (x, max(y - 8, 22)), cv2.FONT_HERSHEY_SIMPLEX,
                .7, (0, 190, 255), 2, cv2.LINE_AA)
    return cv2.imencode('.jpg', image)[1].tobytes()


def inspect_route(frames, gps, progress, lanes=False):
    from ultralytics import YOLO

    validate_gps(gps)
    model = YOLO(str(ROOT / 'models/best.pt'))
    classes = json.loads((ROOT / 'configs/classes.json').read_text())
    if {name: i for i, name in model.names.items()} != classes:
        raise ValueError('Checkpoint labels differ from configs/classes.json')
    assess = load_lane_model() if lanes else None
    times, observations = [], []
    best = {}
    run = 0
    for timestamp, frame in frames:
        if times and timestamp - times[-1] > MAX_GAP:
            model.predictor.trackers[0].reset()
            run += 1
        times.append(timestamp)
        if assess:
            measurement = assess(frame)
            if measurement is not None:
                observations.append((timestamp, measurement))
        result = model.track(frame, persist=True, tracker='bytetrack.yaml',
                             conf=.1, imgsz=640, verbose=False)[0]
        if result.boxes.is_track:
            for box in result.boxes:
                track = (run, int(box.id.item()))
                confidence = float(box.conf.item())
                record = best.setdefault(track, dict(track=len(best)+1, sightings=0, confidence=-1))
                record['sightings'] += 1
                if record['confidence'] >= confidence:
                    continue
                label = model.names[int(box.cls.item())]
                coords = box.xyxy[0].round().int().tolist()
                record.update(label=label, confidence=confidence, timestamp=timestamp,
                              box=coords, evidence=evidence(frame, coords, label))
        if len(times) == 1 or len(times) % 10 == 0:
            progress(len(times))
    if not times:
        raise ValueError('No readable frames')
    progress(len(times))
    return analyze(gps, times, best.values(), observations)


def demo():
    gps = [(t, 12.98 + t * .00009, 80.23) for t in range(34)]
    records = []
    for track, t, label, confidence in [(1, 3, 'D40', .7), (1, 4, 'D40', .9),
                                        (2, 13, 'D01', .8), (3, 17, 'D00', .75),
                                        (4, 36, 'D20', .6)]:
        frame = np.full((320, 600, 3), 95, np.uint8)
        cv2.putText(frame, f'SYNTHETIC   {t}s', (20, 35), 0, .7, (255, 255, 255), 2)
        for x in (0, 600):
            cv2.line(frame, (x, 320), (300, 70), (230, 230, 230), 5)
        if label == 'D40':
            cv2.ellipse(frame, (300, 215), (50, 18), 0, 0, 360, (30, 30, 30), -1)
        else:
            cv2.polylines(frame, [np.array([[300, 155], [287, 200], [316, 225], [308, 265]])],
                          False, (30, 30, 30), 4)
        box = [240, 145, 360, 280]
        records.append(dict(track=track, timestamp=t, label=label, confidence=confidence,
                            box=box, evidence=evidence(frame, box, label)))
    return analyze(gps, range(37), records)
