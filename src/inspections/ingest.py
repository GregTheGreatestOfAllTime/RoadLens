"""Local video/GPX bridge. Share the evidence directory with the local API."""
import csv
import hashlib
import os
from collections import defaultdict
from pathlib import Path
from tempfile import TemporaryDirectory
from uuid import uuid4

from defusedxml import ElementTree as ET
from PIL import Image, ImageDraw

from src.video_gps import extract, timestamp, metres
from .domain import ROOT


def convert_gpx(source, output):
    root = ET.parse(source).getroot()
    points = root.findall(".//{*}trkpt")
    if not points:
        raise ValueError("GPX needs timestamped track points.")
    times = []
    with output.open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["timestamp", "latitude", "longitude"])
        for point in points:
            raw = point.findtext("{*}time")
            if not raw:
                continue
            t = timestamp(raw)
            writer.writerow([t, point.get("lat"), point.get("lon")])
            times.append(t)
    if len(times) < 2:
        raise ValueError("At least two timestamped GPS fixes are required.")
    return min(times)


def load_engine(candidate=False):
    from src.detectors import build_fused_detector, load_pipeline_config

    name = "detectors.stage9-p2.json" if candidate else "detectors.json"
    config = load_pipeline_config(ROOT / "configs" / name)
    if candidate and not (ROOT / config.models["p2_pothole"].checkpoint).is_file():
        raise ValueError("P2 checkpoint unavailable. Disable the optional specialist or provision it.")
    engine = build_fused_detector(config)
    if candidate and "p2_pothole" not in engine.detectors:
        raise ValueError("P2 checkpoint unavailable. Disable the optional specialist or provision it.")
    versions = {}
    for name in engine.detectors:
        with (ROOT / config.models[name].checkpoint).open("rb") as stream:
            versions[name] = hashlib.file_digest(stream, "sha256").hexdigest()[:12]
    return engine, versions


def read(path):
    with path.open(newline="", encoding="utf8") as stream:
        return list(csv.DictReader(stream))


def process(video, gpx, name, offset, interval, limit, candidate, progress, destination,
            engine_loader=load_engine):
    drive_id = destination.name
    with TemporaryDirectory(dir=destination) as tmp:
        out = Path(tmp)
        gps = out / "gps.csv"
        start = convert_gpx(gpx, gps) + offset
        extract(video, gps, out, interval=interval, start=start, interpolate=True)
        frames = read(out / "frames.csv")
        matched = [f for f in frames if f["leg"]]
        if len(matched) < 2:
            raise ValueError("Insufficient GPS overlap. Check GPX times and video start offset.")
        route = read(out / "route.csv")
        if len({p["leg"] for p in route}) != 1:
            raise ValueError("GPS gap or jump. Upload separate continuous clips to avoid bridging a gap.")
        points, positions, distance = [], {}, 0.
        for row in route:
            point = [float(row["latitude"]), float(row["longitude"])]
            if not points or metres(points[-1], point) >= 5:
                if points:
                    distance += metres(points[-1], point)
                points.append(point)
            positions[float(row["gps_time_s"])] = distance
        if len(points) < 2:
            raise ValueError("No measurable travel in the matched GPS track.")
        ratio = len(matched)/len(frames)
        progress(.05, f"GPS matched {len(matched)}/{len(frames)} frames. Loading detectors")
        engine, versions = engine_loader(candidate)
        bins, detections = defaultdict(set), []
        for i, f in enumerate(matched):
            fid = f["frame_id"]
            position = positions[float(f["gps_time_s"])]
            section = min(int(position//100), int((distance-.001)//100))
            bins[section+1].add(min(9, int((position-100*section)//10)))
            path = out / "frames" / (fid+".jpg")
            predictions = engine.predict(str(path))
            if predictions:
                with Image.open(path) as frame:
                    draw = ImageDraw.Draw(frame)
                    for j, box in enumerate(predictions):
                        x, y, r, b = box.bbox_xyxy
                        draw.rectangle((x,y,r,b), outline="#00fbd3", width=4)
                        draw.text((x,max(0,y-26)), f"{box.class_name} {box.confidence:.0%}",
                                  fill="white", font_size=22, stroke_width=2, stroke_fill="black")
                        detections.append(dict(
                            detection_id=f"{drive_id}-{i}-{j}", drive_id=drive_id, frame_id=fid,
                            video_timestamp_s=float(f["video_timestamp_s"]), distance_m=position,
                            latitude=float(f["latitude"]), longitude=float(f["longitude"]),
                            class_name=box.class_name, confidence=box.confidence, bbox_xyxy=box.bbox_xyxy,
                            track_id=box.track_id, model_sources=box.model_sources,
                            model_version=", ".join(f"{m}@{versions[m]}" for m in box.model_sources),
                            evidence_path=f"{drive_id}/{fid}.jpg", gps_quality=ratio))
                    frame.convert("RGB").save(destination / (fid+".jpg"), quality=92)
            progress(.05+.9*(i+1)/len(matched), f"Inspecting frame {i+1} of {len(matched)}")
        drive = dict(drive_id=drive_id, name=name, route=points, gps_quality=ratio,
                     coverage=0, posted_limit_kmh=limit,
                     segment_coverage={n: {"coverage": len(v)/10} for n,v in bins.items()})
        return dict(drive=drive, detections=detections), len(matched), len(frames)


def upload_screen(api):
    import requests
    import streamlit as st

    st.subheader("Inspect a drive")
    st.caption("Local processing requires the full RoadLens installation and a shared evidence folder.")
    with st.form("drive-upload"):
        name = st.text_input("Drive name", max_chars=100)
        a,b = st.columns(2)
        video = a.file_uploader("Dashcam video", type=["mp4", "mov", "avi", "mkv"])
        gpx = b.file_uploader("GPS track", type=["gpx"])
        offset = a.number_input("Video start relative to first GPS fix (seconds)", value=0.)
        interval = b.number_input("Sample interval (seconds)", .25, 10., 1.)
        limit = a.number_input("Posted limit for the entire route (km/h)", 1, 200, value=None)
        candidate = b.checkbox("Include optional P2 pothole detector", value=False)
        st.caption("P2 only detects D40. Its locked-set recall at 0.25 confidence was 20.51%.")
        submit = st.form_submit_button("Process drive", type="primary")
    if not submit:
        return
    if not video or not gpx or not name.strip():
        st.error("Provide a name, dashcam video and GPX file.")
        return
    root = Path(os.getenv("ROADLENS_EVIDENCE", ROOT / "data/processed/inspections/evidence"))
    dest = root / uuid4().hex
    dest.mkdir(parents=True)
    status = st.progress(.01, text="Synchronising GPS")
    try:
        with TemporaryDirectory(dir=dest) as tmp:
            path = Path(tmp) / ("drive"+Path(video.name).suffix)
            path.write_bytes(video.getbuffer())
            payload, matched, total = process(path, gpx, name, offset, interval, limit, candidate,
                                              lambda p,t: status.progress(p,text=t), dest)
        result = requests.post(api+"/inspections", json=payload, timeout=120)
        result.raise_for_status()
        status.progress(1., text="Inspection saved")
        st.success(f"{matched}/{total} GPS matches · {len(payload['detections'])} observations · "
                   f"{result.json()['drive']['segments']} segments. Select this drive in Overview.")
    except Exception as exc:
        status.empty()
        st.error(f"Processing stopped. {exc}")
