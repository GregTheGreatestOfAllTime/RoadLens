"""Sample presentation timestamps and join a GPS CSV, independently of inference."""
import argparse
import csv
import math
from bisect import bisect_left
from datetime import datetime
from pathlib import Path


def timestamp(value):
    """Seconds on a shared clock, or ISO 8601 with an explicit UTC offset."""
    try:
        seconds = float(value)
    except ValueError:
        dt = datetime.fromisoformat(value.replace("Z", "+00:00"))
        if dt.tzinfo is None:
            raise ValueError("ISO timestamps require Z or a UTC offset")
        seconds = dt.timestamp()
    if not math.isfinite(seconds):
        raise ValueError("Expected finite timestamp")
    return seconds


def metres(a, b):
    lat1, lon1, lat2, lon2 = map(math.radians, (*a, *b))
    h = (math.sin((lat2 - lat1) / 2) ** 2
         + math.cos(lat1) * math.cos(lat2) * math.sin((lon2 - lon1) / 2) ** 2)
    return 12742000 * math.asin(math.sqrt(min(1, h)))


def load_track(path, start, gap, length):
    fixes = {}
    skipped = 0
    with path.open(encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        if not {"timestamp", "latitude", "longitude"} <= set(reader.fieldnames or []):
            raise ValueError("GPS CSV needs timestamp,latitude,longitude")
        for row in reader:
            try:
                t = round(timestamp(row["timestamp"]) - start, 6)
                lat, lon = float(row["latitude"]), float(row["longitude"])
                if not (-90 <= lat <= 90 and -180 <= lon <= 180):
                    raise ValueError
            except (TypeError, ValueError, OverflowError):
                skipped += 1
                continue
            if t in fixes and fixes[t] != (lat, lon):
                raise ValueError(f"Conflicting GPS positions at {t}s")
            fixes[t] = (lat, lon)
    if not fixes:
        raise ValueError("No valid GPS fixes. Check coordinates and timestamp format.")
    if skipped:
        print(f"Skipped {skipped} invalid GPS rows")
    times = sorted(fixes)
    track = []
    leg = 0
    distance = 0
    for i, t in enumerate(times):
        if not i or t - times[i - 1] > gap:
            leg += 1
            distance = 0
        else:
            distance += metres(fixes[times[i - 1]], fixes[t])
        track.append(dict(gps_time_s=t, latitude=fixes[t][0], longitude=fixes[t][1],
                          leg=leg, distance_m=round(distance, 3),
                          segment_id=f"L{leg:03}-S{int(distance // length) + 1:05}"))
    return times, track


def match(t, times, track, tolerance):
    i = bisect_left(times, t)
    candidates = range(max(0, i - 1), min(len(times), i + 1))
    nearest = min(candidates, key=lambda k: round(abs(times[k] - t), 6))
    delta = round(times[nearest] - t, 6)
    if abs(delta) > tolerance:
        return dict.fromkeys(track[0], "") | dict(gps_status="unmatched", gps_delta_s=delta)
    return track[nearest] | dict(gps_status="matched", gps_delta_s=delta)


def samples(video, interval):
    import av

    with av.open(str(video)) as container:
        first = previous = None
        due = 0
        for index, frame in enumerate(container.decode(video=0)):
            if frame.pts is None:
                raise ValueError(f"Missing presentation timestamp on frame {index}")
            pts = frame.pts * frame.time_base
            if first is None:
                first = pts
            if previous is not None and pts < previous:
                raise ValueError("Video timestamps moved backwards")
            previous = pts
            elapsed = round(float(pts - first), 6)
            if elapsed >= due:
                yield index, elapsed, frame
                due = round((math.floor(elapsed / interval + 1e-9) + 1) * interval, 6)


def write_csv(path, rows):
    with path.open("w", newline="", encoding="utf8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def extract(video, gps, out, interval=1, start=0, tolerance=.75, gap=3, length=100):
    if not all(math.isfinite(v) and v > 0 for v in (interval, gap, length)):
        raise ValueError("Interval, gap and segment length must be positive")
    if not math.isfinite(tolerance) or tolerance < 0:
        raise ValueError("Tolerance must be nonnegative")
    times, track = load_track(gps, start, gap, length)
    frames = out / "frames"
    frames.mkdir(parents=True, exist_ok=True)
    if any(frames.iterdir()):
        raise ValueError("Use a fresh output folder to avoid mixing video runs")
    rows = []
    for index, t, frame in samples(video, interval):
        name = f"frame_{index:09}"
        frame.to_image().save(frames / f"{name}.jpg", quality=95)
        rows.append(dict(frame_id=name, video_timestamp_s=t) | match(t, times, track, tolerance))
    if not rows:
        raise ValueError("No video frames decoded")
    write_csv(out / "frames.csv", rows)
    # Keep all fixes in the video window plus any matched endpoint fixes.
    used = {r["gps_time_s"] for r in rows}
    route = [p for p in track if 0 <= p["gps_time_s"] <= rows[-1]["video_timestamp_s"]
             or p["gps_time_s"] in used]
    if route:
        write_csv(out / "route.csv", route)
    count = sum(r["gps_status"] == "matched" for r in rows)
    print(f"{count}/{len(rows)} frames matched. Output: {out}")
    if not count:
        print("No matches. Check --video-start, time units and GPS coverage.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("video", type=Path)
    parser.add_argument("gps", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--interval", type=float, default=1, help="Sampling interval in seconds")
    parser.add_argument("--video-start", dest="start", type=timestamp, default=0,
                        help="GPS clock at first video frame (seconds or ISO with zone)")
    parser.add_argument("--tolerance", type=float, default=.75, help="Maximum mismatch in seconds")
    parser.add_argument("--gap", type=float, default=3, help="Start new leg after this GPS gap (s)")
    parser.add_argument("--length", type=float, default=100, help="Segment length in metres")
    extract(**vars(parser.parse_args()))
