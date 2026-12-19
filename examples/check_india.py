"""Rerun the five Indian samples and check each frame against the raw GPS file."""
import argparse
import json
from collections import Counter
from pathlib import Path

from examples.india_drives import CLIPS, DATA, unique_fixes
from src.audit import run
from src.segment_report import read
from src.video_gps import write_csv


def check(out, points):
    frames = read(out / "audit.csv")
    observations = read(out / "observations.csv")
    segments = read(out / "segments.csv")
    tracks = read(out / "hazards.csv")
    points = unique_fixes(points)
    origin = points[0]["ts"]
    expected = {p["ts"] - origin: (p["lat"], p["lon"]) for p in points}
    counts = Counter(o["frame_id"] for o in observations)
    for i, frame in enumerate(frames):
        if float(frame["video_timestamp_s"]) != i:
            raise ValueError(f"Unexpected sample cadence at {i}")
        gps = (float(frame["latitude"]), float(frame["longitude"])) if frame["segment_id"] else None
        if gps != expected.get(1000*i) or counts[frame["frame_id"]] != int(frame["total_detections"]):
            raise ValueError(f"Incorrect GPS or detection count at {i}")
    statuses = Counter(o["status"] for o in observations)
    return dict(city=out.name, frames=len(frames), matched=sum(bool(f["segment_id"]) for f in frames),
                distance_m=read(out / "route.csv")[-1]["distance_m"], boxes=len(observations),
                tracks=len(tracks), **{s: statuses[s] for s in
                                      ("confirmed", "unverified", "duplicate", "rejected")},
                surface_tracks=sum(float(h["surface_score"]) > 0 for h in tracks),
                segments=len(segments), prioritized=sum(bool(s["priority_rank"]) for s in segments))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--check-only", action="store_true")
    args = parser.parse_args()
    gps = DATA / "raw/gps_tracks.json"
    data = json.loads(gps.read_text())
    results = []
    for city, clip in CLIPS.items():
        out = args.out / city
        if not args.check_only:
            run(DATA / "processed" / city / "drive.mp4", gps, out, 1, 0, .05, clip=clip)
        results.append(check(out, data[clip]))
        print(results[-1], flush=True)
    write_csv(args.out / "summary.csv", results)


if __name__ == "__main__":
    main()
