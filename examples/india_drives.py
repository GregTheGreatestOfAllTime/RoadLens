"""Reconstruct 1 Hz Indian dashcam sequences from ThirdEye Labs (CC BY 4.0)."""
import csv
import json
import tarfile
from io import BytesIO
from pathlib import Path

import av
from PIL import Image

DATA = Path(__file__).resolve().parents[1] / "data"
CLIPS = {
    "faridabad": "0049d23b-5aaf-4bc4-9f9c-a9c2c03dbc9e",
    "gurugram": "000ebc57-d7e6-4e62-97a6-2cbc399724a1",
    "chandigarh": "00263864-d94b-44c5-8eb9-4e51093e59f4",
    "delhi": "0031e84e-43d4-4457-b85b-d90163c7267e",
    "panipat": "0016b97d-ddc3-4d5f-8e7f-414fd7240399",
}


def unique_fixes(points):
    """Panipat has duplicate rows. Reject conflicting locations for the same time."""
    fixes = {}
    for point in points:
        previous = fixes.setdefault(point["ts"], point)
        if (previous["lat"], previous["lon"]) != (point["lat"], point["lon"]):
            raise ValueError(f"Conflicting GPS locations at {point['ts']}")
    return [fixes[t] for t in sorted(fixes)]


def convert(archive, fixes, city, clip):
    out = DATA / "processed" / city
    out.mkdir(parents=True, exist_ok=True)
    points = unique_fixes(fixes[clip])
    frames = sorted(m.name for m in archive if m.name.startswith(clip + "_")
                    and m.name.endswith(".jpg"))
    count = 180 if city == "faridabad" else 60
    points = points[:count]
    if not points or frames != [f"{clip}_{i:04}.jpg" for i in range(count)]:
        raise ValueError(f"Incomplete or unexpected clip: {city}")
    origin = points[0]["ts"]
    if any(p["ts"] - origin != i * 1000 for i, p in enumerate(points)):
        raise ValueError(f"Expected continuous one-second GPS for {city}")
    with (out / "gps.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["timestamp", "latitude", "longitude"])
        for point in points:
            writer.writerow([(point["ts"] - origin) / 1000, point["lat"], point["lon"]])
    with av.open(str(out / "drive.mp4"), "w") as video:
        stream = video.add_stream("mpeg4", rate=1)
        stream.bit_rate = 8_000_000
        stream.codec_context.qmax = 3
        for index, name in enumerate(frames):
            image = Image.open(BytesIO(archive.extractfile(name).read())).convert("RGB")
            if index == 0:
                stream.width, stream.height = image.size
            frame = av.VideoFrame.from_image(image)
            frame.pts = index
            video.mux(stream.encode(frame))
        video.mux(stream.encode())
    print(city, clip, len(points), "fixes, first GPS timestamp (ms)", origin)


if __name__ == "__main__":
    tracks = json.loads((DATA / "raw/gps_tracks.json").read_text())
    with tarfile.open(DATA / "raw/train-00000-of-00646.tar") as archive:
        for city, clip in CLIPS.items():
            convert(archive, tracks, city, clip)
