"""Sample presentation timestamps and join a GPS CSV, independently of inference."""
import argparse
import hashlib
import csv
import math
import json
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


def gps_rows(path, clip):
    with path.open(encoding="utf-8-sig", newline="") as f:
        if path.suffix.lower() == ".json":
            data = json.load(f)
            if isinstance(data, dict):
                if clip not in data:
                    raise ValueError("Provide a valid ThirdEye clip ID for this GPS file")
                data = data[clip]
            if not isinstance(data, list):
                raise ValueError("Expected a list of ThirdEye fixes")
            # ThirdEye clocks are milliseconds, relative to the earliest valid fix.
            for point in data:
                yield (point.get("ts"), point.get("lat"), point.get("lon")) if isinstance(
                    point, dict) else (None, None, None)
        else:
            reader = csv.DictReader(f)
            if not {"timestamp", "latitude", "longitude"} <= set(reader.fieldnames or []):
                raise ValueError("GPS CSV needs timestamp,latitude,longitude")
            for row in reader:
                yield row["timestamp"], row["latitude"], row["longitude"]


def segment_id(leg, distance, length):
    return f"L{leg:03}-S{int(distance // length) + 1:05}"


def load_track(path, start, gap, length, clip=None, stats=None):
    if not math.isfinite(start):
        raise ValueError("Expected a finite video start")
    if stats is None:
        stats = {}
    stats.update(invalid=0, duplicates=0, spikes=0, jumps=0, gaps=0, suppressed_steps=0)
    fixes = {}
    relative = path.suffix.lower() == ".json"
    for raw, latitude, longitude in gps_rows(path, clip):
        try:
            t = timestamp(raw) / (1000 if relative else 1)
            lat, lon = float(latitude), float(longitude)
            if not (-90 <= lat <= 90 and -180 <= lon <= 180):
                raise ValueError
        except (TypeError, ValueError, OverflowError, AttributeError):
            stats["invalid"] += 1
            continue
        if t in fixes:
            if fixes[t] != (lat, lon):
                raise ValueError(f"Conflicting GPS positions at {t}s")
            stats["duplicates"] += 1
        fixes[t] = (lat, lon)
    if not fixes:
        raise ValueError("No valid GPS fixes. Check coordinates and timestamp format.")
    origin = min(fixes) if relative else 0
    cleaned = {}
    for t, point in fixes.items():
        key = round(t - origin - start, 6)
        if key in cleaned and cleaned[key] != point:
            raise ValueError("Conflicting GPS positions within a microsecond")
        cleaned[key] = point
    fixes = cleaned

    def jump(a, b):
        return metres(fixes[a], fixes[b]) > 10 + 120 * (b - a)

    times = sorted(fixes)
    spikes = {b for a, b, c in zip(times, times[1:], times[2:])
              if c - a <= gap and jump(a, b) and jump(b, c) and not jump(a, c)}
    stats["spikes"] = len(spikes)
    times = [t for t in times if t not in spikes]
    track = []
    leg = 0
    for i, t in enumerate(times):
        reason = ("start" if not i else "gaps" if t - times[i-1] > gap
                  else "jumps" if jump(times[i-1], t) else "")
        if reason:
            if i:
                stats[reason] += 1
            leg += 1
            distance = 0
            anchor = fixes[t]
        else:
            step = metres(anchor, fixes[t])
            if step >= 5:
                distance += step
                anchor = fixes[t]
            else:
                stats["suppressed_steps"] += 1
        track.append(dict(gps_time_s=t, latitude=fixes[t][0], longitude=fixes[t][1],
                          leg=leg, distance_m=round(distance, 3),
                          segment_id=segment_id(leg, distance, length)))
    return times, track


def match(t, times, track, tolerance, interpolate=False, length=100):
    i = bisect_left(times, t)
    candidates = range(max(0, i - 1), min(len(times), i + 1))
    nearest = min(candidates, key=lambda k: round(abs(times[k] - t), 6))
    delta = round(times[nearest] - t, 6)
    if abs(delta) > tolerance:
        return dict.fromkeys(track[0], "") | dict(gps_status="unmatched", gps_delta_s=delta)
    if interpolate and delta and 0 < i < len(times):
        a, b = track[i-1], track[i]
        span = times[i] - times[i-1]
        if span <= 2 and a["leg"] == b["leg"] and abs(a["longitude"] - b["longitude"]) < 180:
            ratio = (t - times[i-1]) / span
            point = {k: a[k] + ratio * (b[k] - a[k])
                     for k in ("latitude", "longitude", "distance_m")}
            return point | dict(gps_time_s=t, leg=a["leg"], gps_status="interpolated",
                                segment_id=segment_id(a["leg"], point["distance_m"], length),
                                gps_delta_s=delta)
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


def extract(video, gps, out, interval=1, start=0, tolerance=.75, gap=3, length=100,
            clip=None, interpolate=False):
    if not all(math.isfinite(v) and v > 0 for v in (interval, gap, length)):
        raise ValueError("Interval, gap and segment length must be positive")
    if not math.isfinite(tolerance) or tolerance < 0:
        raise ValueError("Tolerance must be nonnegative")
    stats = dict(video_start=start, tolerance_s=tolerance, length_m=length, clip=clip)
    times, track = load_track(gps, start, gap, length, clip, stats)
    frames = out / "frames"
    frames.mkdir(parents=True, exist_ok=True)
    if any(frames.iterdir()):
        raise ValueError("Use a fresh output folder to avoid mixing video runs")
    rows = []
    for index, t, frame in samples(video, interval):
        name = f"frame_{index:09}"
        frame.to_image().save(frames / f"{name}.jpg", quality=95)
        digest = hashlib.sha256((frames / f"{name}.jpg").read_bytes()).hexdigest()
        rows.append(dict(frame_id=name, video_timestamp_s=t, image_sha256=digest)
                    | match(t, times, track, tolerance, interpolate, length))
    if not rows:
        raise ValueError("No video frames decoded")
    write_csv(out / "frames.csv", rows)
    # Keep all fixes in the video window plus any matched endpoint fixes.
    used = {r["gps_time_s"] for r in rows}
    route = [p for p in track if 0 <= p["gps_time_s"] <= rows[-1]["video_timestamp_s"]
             or p["gps_time_s"] in used]
    if any(r["gps_status"] == "interpolated" for r in rows):
        route.extend({k: r[k] for k in track[0]} for r in rows if r["gps_status"] == "interpolated")
        route.sort(key=lambda p: p["gps_time_s"])
    if route:
        write_csv(out / "route.csv", route)
    count = sum(bool(r["segment_id"]) for r in rows)
    stats.update(frames=len(rows), unmatched=len(rows)-count, first_fix_s=times[0],
                 last_fix_s=times[-1], last_frame_s=rows[-1]["video_timestamp_s"],
                 interpolated=sum(r["gps_status"] == "interpolated" for r in rows))
    (out / "gps_quality.json").write_text(json.dumps(stats, indent=2))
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
    parser.add_argument("--clip", help="ThirdEye clip ID when using gps_tracks.json")
    parser.add_argument("--interpolate", action="store_true")
    extract(**vars(parser.parse_args()))
