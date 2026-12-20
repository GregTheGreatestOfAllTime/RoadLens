"""Application contract for already synchronized detections and inspection routes."""
import json
import math
from pathlib import Path
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from src.video_gps import metres

ROOT = Path(__file__).resolve().parents[2]
WEIGHTS = json.loads((ROOT / "configs/class_weights.json").read_text())
CLASSES = json.loads((ROOT / "configs/classes.json").read_text())
Defect = Literal["D00", "D01", "D10", "D20", "D40", "D44"]
Identifier = Annotated[str, Field(pattern=r"^[a-zA-Z0-9_-]{1,64}$")]
Latitude = Annotated[float, Field(ge=-90, le=90)]
Longitude = Annotated[float, Field(ge=-180, le=180)]
Coordinate = tuple[Latitude, Longitude]


class Payload(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False, str_strip_whitespace=True)


class Drive(Payload):
    drive_id: Identifier
    name: str = Field(min_length=1, max_length=100)
    route: list[Coordinate] = Field(min_length=2, max_length=100000)
    is_mock: bool = False


class Detection(Payload):
    detection_id: Identifier
    drive_id: Identifier
    frame_id: Identifier
    class_name: Defect
    class_id: int | None = None
    confidence: float = Field(ge=0, le=1)
    bbox_xyxy: tuple[float, float, float, float]
    latitude: Latitude
    longitude: Longitude
    video_timestamp_s: float = Field(ge=0)
    distance_m: float | None = Field(default=None, ge=0)
    track_id: Identifier | int | None = None
    evidence_path: str | None = Field(
        default=None, max_length=240,
        pattern=r"^(?:[a-zA-Z0-9_-]+/)*[a-zA-Z0-9_-]+\.(?:jpg|jpeg|png|webp)$")

    @model_validator(mode="after")
    def validate_box(self):
        x, y, r, b = self.bbox_xyxy
        if not (0 <= x < r and 0 <= y < b):
            raise ValueError("Expected positive-area pixel coordinates in xyxy order")
        if self.class_id is not None and self.class_id != CLASSES[self.class_name]:
            raise ValueError("class_id and class_name disagree")
        self.class_id = CLASSES[self.class_name]
        return self


def between(a, b, fraction):
    return [v + fraction * (w - v) for v, w in zip(a, b)]


def sections(route):
    """Split the travelled polyline, retaining intermediate points and a partial tail."""
    start = total = 0.0
    points = [route[0]]
    for a, b in zip(route, route[1:]):
        length = metres(a, b)
        if not length:
            continue
        if length > 5000:
            raise ValueError("Split GPS gaps exceeding 5 km into separate drives")
        while total + length >= start + 100:
            end = between(a, b, (start + 100 - total) / length)
            yield start, start + 100, points + [end]
            points = [end]
            start += 100
        total += length
        if points[-1] != b:
            points.append(b)
    if total - start > .001:
        yield start, total, points
    if total <= .001:
        raise ValueError("Drive has no measurable length")


def locate(detection, segments):
    """Project onto the closest traversed edge, using supplied chainage on loops."""
    best = (math.inf, 0, "")
    lat, lon = detection.latitude, detection.longitude
    scale = math.cos(math.radians(lat))
    offset = detection.distance_m
    for segment in segments:
        start, end = segment["start_m"], segment["end_m"]
        if offset is not None and not start <= offset <= end:
            continue
        points = segment["route"]
        cursor = start
        for a, b in zip(points, points[1:]):
            size = metres(a, b)
            if not size:
                continue
            if offset is None:
                dx, dy = (b[1]-a[1])*scale, b[0]-a[0]
                ratio = ((lon-a[1])*scale*dx + (lat-a[0])*dy) / (dx*dx + dy*dy)
            else:
                ratio = (offset - cursor)/size
            ratio = min(1., max(0., ratio))
            error = metres((lat, lon), between(a, b, ratio))
            distance = min(end, cursor + ratio*size)
            if error < best[0]:
                best = (error, distance, segment["segment_id"])
            cursor += size
    if best[0] > 50:
        raise ValueError("GPS or supplied distance is outside the drive (50 m tolerance)")
    distance = offset if offset is not None else best[1]
    index = min(int(round(distance, 6) // 100), len(segments)-1)
    return distance, segments[index]["segment_id"]


def rank(segments, detections):
    """Count a given class/track once per drive. Keep raw observations accessible."""
    lookup = {s["segment_id"]: s for s in segments}
    for s in segments:
        s.update(observations=0, defects=0, score=0., rank=None, partial=s["end_m"]-s["start_m"] < 99.999)
    seen = set()
    for d in sorted(detections, key=lambda row: (-row["confidence"], row["detection_id"])):
        s = lookup[d["segment_id"]]
        s["observations"] += 1
        key = (d["drive_id"], d["class_name"], str(d["track_id"]))
        if d["track_id"] is not None and key in seen:
            continue
        seen.add(key)
        s["defects"] += 1
        s["score"] += WEIGHTS[d["class_name"]] * d["confidence"]
    ordered = sorted(segments, key=lambda s: (-round(s["score"], 3), s["segment_id"]))
    previous = None
    for i, s in enumerate(ordered, 1):
        score = s["score"] = round(s["score"], 3)
        s["condition"], s["priority"] = (
            ("No scored evidence", "Unranked") if not score else
            ("Heavy damage", "High") if score >= 6 else
            ("Moderate damage", "Medium") if score >= 3 else ("Light damage", "Low"))
        if score:
            if score != previous:
                current = i
            s["rank"] = current
        previous = score
    return ordered
