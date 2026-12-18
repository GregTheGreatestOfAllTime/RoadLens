"""End-to-end local road audit with independent per-class ByteTrack instances."""
import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path
from types import SimpleNamespace

from .scoring import calculate_damage_score
from .segment_report import read, report
from .video_gps import extract, timestamp, write_csv

ROOT = Path(__file__).resolve().parents[1]


class Tracks:
    def __init__(self):
        self.trackers = {}
        self.epoch = 0
        self.previous = None

    def assign(self, boxes, t, leg):
        from ultralytics.trackers.byte_tracker import BYTETracker

        if self.previous and (t - self.previous[0] > 1.5 or self.previous[1] != leg):
            self.trackers.clear()
            self.epoch += 1
        self.previous = (t, leg)
        ids = [None] * len(boxes)
        for cls in set(self.trackers) | set(map(int, boxes.cls)):
            if cls not in self.trackers:
                self.trackers[cls] = BYTETracker(SimpleNamespace(
                    track_high_thresh=.25, track_low_thresh=.1, new_track_thresh=.25,
                    track_buffer=1, match_thresh=.8, fuse_score=False))
            tracker = self.trackers[cls]
            indices = (boxes.cls == cls).nonzero()[0]
            tracker.update(boxes[indices])
            # Include provisional first sightings, which update() omits until confirmed.
            for track in tracker.tracked_stracks:
                if track.frame_id == tracker.frame_id:
                    ids[indices[int(track.idx)]] = f"{self.epoch}-{cls}-{track.track_id}"
        return ids


def summarize(out, best):
    groups = defaultdict(list)
    with (out / "hazards.csv").open("w", newline="", encoding="utf8") as f:
        writer = csv.DictWriter(f, fieldnames=["track_id", "frame_id", "segment_id",
                                              "class_name", "confidence", "score",
                                              "latitude", "longitude"])
        writer.writeheader()
        for track_id, item in best.items():
            writer.writerow(dict(track_id=track_id, **item))
            if item["segment_id"]:
                groups[item["segment_id"]].append(item)
    segments = read(out / "segments.csv")
    bounds = {}
    if segments:
        for point in read(out / "route.csv"):
            distance = float(point["distance_m"])
            lo, hi = bounds.get(point["leg"], (distance, distance))
            bounds[point["leg"]] = (min(lo, distance), max(hi, distance))
    for segment in segments:
        leg, number = segment["segment_id"][1:].split("-S")
        start = (int(number) - 1) * 100
        lo, hi = bounds[str(int(leg))]
        span = round(min(hi, start + 100) - max(lo, start), 2)
        segment["route_span_m"] = span
        segment["partial"] = span < 100
        group = groups[segment["segment_id"]]
        segment["track_count"] = len(group)
        segment["track_score"] = sum(h["score"] for h in group)
    if segments:
        order = sorted(segments, key=lambda s: (-s["track_score"], s["segment_id"]))
        for rank, item in enumerate(order, 1):
            item["track_rank"] = rank
        write_csv(out / "segments.csv", segments)


def analyse(out, synthetic=False, progress=None):
    from ultralytics import YOLO

    model = YOLO(str(ROOT / "models/best.pt"))
    weights = json.loads((ROOT / "configs/class_weights.json").read_text())
    classes = json.loads((ROOT / "configs/classes.json").read_text())
    if {name: i for i, name in model.names.items()} != classes or set(weights) != set(classes):
        raise ValueError("Checkpoint and configured classes disagree")
    frames = read(out / "frames.csv")
    annotated = out / "annotated"
    annotated.mkdir(exist_ok=True)
    scores, best = [], {}
    tracks = Tracks()
    for i, frame in enumerate(frames):
        name = frame["frame_id"]
        path = out / "frames" / (name + ".jpg")
        result = model.predict(str(path), conf=.25, imgsz=640, batch=1, verbose=False)[0]
        boxes = result.boxes.cpu().numpy()
        ids = tracks.assign(boxes, float(frame["video_timestamp_s"]), frame["leg"])
        detections = []
        for j, (cls, conf) in enumerate(zip(boxes.cls, boxes.conf)):
            label = model.names[int(cls)]
            detection = dict(class_name=label, confidence=float(conf))
            detections.append(detection)
            key = ids[j] or f"single-{name}-{j}"
            if key not in best or conf > best[key]["confidence"]:
                best[key] = dict(frame_id=name, segment_id=frame["segment_id"],
                                 latitude=frame["latitude"], longitude=frame["longitude"],
                                 score=calculate_damage_score([detection], weights)["damage_score"],
                                 **detection)
        score = calculate_damage_score(detections, weights)
        scores.append(dict(image_id=name, damage_score=score["damage_score"],
                           total_detections=score["total_detections"],
                           **{k + "_count": v for k, v in score["class_counts"].items()}))
        result.save(filename=str(annotated / path.name))
        if progress:
            progress((i + 1) / len(frames))
    write_csv(out / "scores.csv", scores)
    report(out, synthetic)
    summarize(out, best)


def run(video, gps, out, interval=.25, start=0, tolerance=.75, synthetic=False, progress=None):
    extract(video, gps, out, interval=interval, start=start, tolerance=tolerance)
    analyse(out, synthetic, progress)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("video", "gps", "out"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--interval", type=float, default=.25)
    parser.add_argument("--video-start", dest="start", type=timestamp, default=0)
    parser.add_argument("--tolerance", type=float, default=.75)
    parser.add_argument("--synthetic", action="store_true")
    run(**vars(parser.parse_args()))
