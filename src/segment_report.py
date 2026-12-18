"""Join video_gps.py output to predict.py output without loading the model."""
import argparse
import csv
import math
from collections import defaultdict
from html import escape
from pathlib import Path
from statistics import mean

if __package__:
    from .video_gps import write_csv
else:
    from video_gps import write_csv


def read(path):
    with path.open(newline="", encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def aggregate(frames, scores):
    by_id = {s["image_id"]: s for s in scores}
    if (not frames or len(by_id) != len(scores) or len(scores) != len(frames)
            or set(by_id) != {f["frame_id"] for f in frames}):
        raise ValueError("Expected exactly one prediction per frame. Check the run and frame IDs.")
    groups = defaultdict(list)
    rows = []
    for frame in frames:
        score = by_id[frame["frame_id"]]
        counts = {k: int(v) for k, v in score.items() if k.endswith("_count")}
        total = int(score["total_detections"])
        damage = float(score["damage_score"])
        if sum(counts.values()) != total or not math.isfinite(damage) or damage < 0:
            raise ValueError(f"Invalid scores for {frame['frame_id']}")
        classes = "|".join(k[:-6] for k, v in counts.items() if v)
        row = frame | dict(detected_classes=classes, total_detections=total,
                           image_damage_score=damage, segment_damage_score="") | counts
        rows.append(row)
        if row["segment_id"]:
            groups[row["segment_id"]].append(row)
    segments = []
    for segment, group in groups.items():
        value = mean(r["image_damage_score"] for r in group)
        for row in group:
            row["segment_damage_score"] = value
        segments.append(dict(segment_id=segment, segment_damage_score=value,
                             frame_count=len(group),
                             total_detections=sum(r["total_detections"] for r in group)))
    segments.sort(key=lambda s: (-s["segment_damage_score"], s["segment_id"]))
    return rows, [dict(rank=i, **s) for i, s in enumerate(segments, 1)]


def make_map(route, rows, synthetic):
    import folium

    legs = defaultdict(list)
    for point in route:
        legs[point["leg"]].append((float(point["latitude"]), float(point["longitude"])))
    chart = folium.Map(tiles="OpenStreetMap", control_scale=True)
    label = "Synthetic GPS sample" if synthetic else "RoadLens"
    chart.get_root().html.add_child(folium.Element(
        '<div style="position:fixed;top:12px;left:55px;z-index:1000;background:white;'
        'padding:10px;font:14px sans-serif;border-radius:5px">'
        f'<b>{label}</b> &nbsp; <span style="color:#165aaa">Blue route</span>'
        ' &nbsp; <span style="color:#bb3020">Red detections</span></div>'))
    for points in legs.values():
        if len(points) > 1:
            folium.PolyLine(points, color="#165aaa", weight=4).add_to(chart)
        else:
            folium.CircleMarker(points[0], radius=3, color="#165aaa").add_to(chart)
    markers = defaultdict(list)
    for r in rows:
        if r["segment_id"] and r["total_detections"]:
            markers[(float(r["latitude"]), float(r["longitude"]))].append(
                f"{r['segment_id']} · {r['video_timestamp_s']} s · {r['detected_classes']} "
                f"({r['total_detections']}) · frame score {r['image_damage_score']:.2f} "
                f"· segment mean {r['segment_damage_score']:.2f}")
    for point, labels in markers.items():
        folium.CircleMarker(point, radius=7, color="white", weight=2,
                            fill=True, fill_color="#bb3020", fill_opacity=1,
                            tooltip="<br>".join(map(escape, labels))).add_to(chart)
    chart.fit_bounds(chart.get_bounds(), padding=(55, 55), max_zoom=18)
    return chart


def report(out, synthetic=False):
    rows, segments = aggregate(read(out / "frames.csv"), read(out / "scores.csv"))
    write_csv(out / "audit.csv", rows)
    with (out / "segments.csv").open("w", newline="", encoding="utf8") as f:
        writer = csv.DictWriter(f, fieldnames=["rank", "segment_id", "segment_damage_score",
                                              "frame_count", "total_detections"])
        writer.writeheader()
        writer.writerows(segments)
    if segments:
        make_map(read(out / "route.csv"), rows, synthetic).save(str(out / "map.html"))
    else:
        print("No matched frames. Skipping the map.")
    print(f"{len(rows)} frames, {len(segments)} ranked segments in {out}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--synthetic", action="store_true", help="Label the map as simulated")
    report(**vars(parser.parse_args()))
