"""End-to-end local road audit with adaptive tracking and reviewable evidence."""
import argparse
import csv
import hashlib
import json
from collections import defaultdict
from pathlib import Path
from statistics import median
from types import SimpleNamespace

from .evidence import MASK, RoadMask, SparseTracks, classify, describe, visibility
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
        for cls in range(6):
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



COLUMNS = ("track_id frame_id time_s segment_id leg distance_m latitude longitude class_name "
           "confidence score x1 y1 x2 y2 road_fraction area_fraction visibility visibility_weight "
           "flags status reason tracker").split()


def export(path, rows, columns):
    with path.open("w", newline="", encoding="utf8") as f:
        writer = csv.DictWriter(f, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def summarize(out, best, length=100):
    groups = defaultdict(list)
    export(out / "hazards.csv", (dict(item, track_id=k) for k, item in best.items()),
           COLUMNS + ["sightings", "usable", "surface_score"])
    for item in best.values():
        if item["segment_id"]:
            groups[item["segment_id"]].append(item)
    segments = read(out / "segments.csv")
    bounds = {}
    if segments:
        for point in read(out / "route.csv"):
            distance = float(point["distance_m"])
            lo, hi = bounds.get(point["leg"], (distance, distance))
            bounds[point["leg"]] = (min(lo, distance), max(hi, distance))
    coverage = defaultdict(set)
    frames = read(out / "audit.csv") if (out / "audit.csv").exists() else []
    for frame in frames:
        if frame["segment_id"]:
            coverage[frame["segment_id"]].add(int(float(frame["distance_m"]) % length * 10 / length))
    for segment in segments:
        sid = segment["segment_id"]
        leg, number = sid[1:].split("-S")
        start = (int(number) - 1) * length
        lo, hi = bounds[str(int(leg))]
        span = round(max(0, min(hi, start + length) - max(lo, start)), 2)
        group = groups[sid]
        fraction = len(coverage[sid]) / 10
        surface = sum(h.get("surface_score", 0) for h in group)
        reason = ("partial" if span < length else "sparse_coverage" if fraction < .5
                  else "insufficient_evidence" if not surface else "eligible")
        segment.update(route_span_m=span, partial=span < length, track_count=len(group),
                       track_score=sum(h["score"] for h in group),
                       confirmed_surface=sum(h.get("surface_score", 0) > 0 for h in group),
                       marking_tracks=sum(h.get("class_name") == "D44" for h in group),
                       coverage=fraction, evidence=reason, priority_score=round(surface*fraction, 6),
                       priority_rank="")
    order = sorted(segments, key=lambda s: (-s["track_score"], s["segment_id"]))
    for rank, item in enumerate(order, 1):
        item["track_rank"] = rank
    eligible = sorted((s for s in segments if s["evidence"] == "eligible"),
                      key=lambda s: -s["priority_score"])
    for rank, item in enumerate(eligible, 1):
        item["priority_rank"] = (eligible[rank-2]["priority_rank"] if rank > 1 and
                                 eligible[rank-2]["priority_score"] == item["priority_score"] else rank)
    if segments:
        write_csv(out / "segments.csv", segments)
    by_segment = {s["segment_id"]: s for s in segments}
    for frame in frames:
        for key in ("priority_score", "priority_rank", "evidence"):
            frame[key] = by_segment.get(frame["segment_id"], {}).get(key, "")
    if frames:
        write_csv(out / "audit.csv", frames)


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
    scores, observations = [], []
    times = [float(f["video_timestamp_s"]) for f in frames]
    sparse = len(times) < 2 or median(b-a for a, b in zip(times, times[1:])) > .5
    tracks = SparseTracks() if sparse else Tracks()
    road = RoadMask() if MASK.is_file() else None
    for i, frame in enumerate(frames):
        name = frame["frame_id"]
        path = out / "frames" / (name + ".jpg")
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        if frame.get("image_sha256", digest) != digest:
            raise ValueError(f"Frame changed after extraction: {name}")
        result = model.predict(str(path), conf=.25 if sparse else .1, imgsz=640,
                               batch=1, verbose=False)[0]
        boxes = result.boxes.cpu().numpy()
        ids = None if sparse else tracks.assign(boxes, times[i], frame["leg"])
        keep = boxes.conf >= .25
        mask = road(result.orig_img) if road and keep.any() else None
        light, quality = visibility(result.orig_img)
        frame.update(visibility=light, mask_status="disabled" if not road else
                     "unused" if not keep.any() else "unavailable" if mask is None else "assessed")
        detections, rows = [], []
        for j, (cls, conf) in enumerate(zip(boxes.cls, boxes.conf)):
            if not keep[j]:
                continue
            detection = dict(class_name=model.names[int(cls)], confidence=float(conf))
            detections.append(detection)
            rows.append(dict(frame_id=name, time_s=times[i], segment_id=frame["segment_id"],
                             leg=frame["leg"], distance_m=float(frame["distance_m"] or 0),
                             latitude=frame["latitude"], longitude=frame["longitude"],
                             score=calculate_damage_score([detection], weights)["damage_score"],
                             tracker="sparse" if sparse else "bytetrack",
                             track_id=None if sparse else ids[j] or f"single-{name}-{j}",
                             visibility=light, visibility_weight=quality, **detection,
                             **describe(result.orig_img, mask, boxes.xyxy[j], light)))
        if sparse:
            tracks.assign(rows)
        observations.extend(rows)
        score = calculate_damage_score(detections, weights)
        scores.append(dict(image_id=name, image_sha256=digest,
                           damage_score=score["damage_score"],
                           total_detections=score["total_detections"],
                           **{k + "_count": v for k, v in score["class_counts"].items()}))
        result[keep].save(filename=str(annotated / path.name))
        if progress:
            progress((i + 1) / len(frames))
    best = classify(observations)
    export(out / "observations.csv", observations, COLUMNS)
    export(out / "review_queue.csv",
           (dict(row, reviewer_label="", reviewer_notes="") for row in observations
            if row["status"] != "duplicate" and (row["visibility"] != "normal" or
               row["flags"] or row["confidence"] >= .5 or row["class_name"] == "D10")),
           COLUMNS + ["reviewer_label", "reviewer_notes"])
    write_csv(out / "frames.csv", frames)
    write_csv(out / "scores.csv", scores)
    report(out, synthetic, observations)
    stats = json.loads((out / "gps_quality.json").read_text())
    summarize(out, best, stats["length_m"])


def run(video, gps, out, interval=.25, start=0, tolerance=.75, synthetic=False, progress=None,
        clip=None, interpolate=False):
    extract(video, gps, out, interval=interval, start=start, tolerance=tolerance,
            clip=clip, interpolate=interpolate)
    analyse(out, synthetic, progress)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("video", "gps", "out"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--interval", type=float, default=.25)
    parser.add_argument("--video-start", dest="start", type=timestamp, default=0)
    parser.add_argument("--tolerance", type=float, default=.75)
    parser.add_argument("--clip", help="ThirdEye clip ID")
    parser.add_argument("--interpolate", action="store_true")
    parser.add_argument("--synthetic", action="store_true")
    run(**vars(parser.parse_args()))
