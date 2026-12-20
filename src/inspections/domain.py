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


Source = Literal["primary", "rdd", "pothole", "p2_pothole"]
Fraction = Annotated[float, Field(ge=0, le=1)]


class Coverage(Payload):
    gps_quality: Fraction | None = None
    coverage: Fraction | None = None
    posted_limit_kmh: int | None = Field(default=None, gt=0, le=200)


class Drive(Coverage):
    segment_coverage: dict[int, Coverage] = Field(default_factory=dict)
    drive_id: Identifier
    name: str = Field(min_length=1, max_length=100)
    route: list[Coordinate] = Field(min_length=2, max_length=100000)
    is_mock: bool = False


class Detection(Payload):
    detector_source: Source | None = None
    model_sources: list[Source] = Field(default_factory=list, max_length=4)
    model_version: str | None = Field(default=None, max_length=200)
    gps_quality: Fraction | None = None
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
        if self.detector_source and self.detector_source not in self.model_sources:
            self.model_sources.insert(0, self.detector_source)
        if self.model_sources:
            self.detector_source = self.model_sources[0]
        if self.class_name != "D40" and {"pothole", "p2_pothole"}.intersection(self.model_sources):
            raise ValueError("Pothole specialists only support D40")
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


POLICY = json.loads((ROOT / "configs/inspection_policy.json").read_text())


def overlap(a, b):
    x, y, r, bottom = a
    u, v, w, h = b
    area = max(0, min(r, w)-max(x, u))*max(0, min(bottom, h)-max(y, v))
    return area / ((r-x)*(bottom-y)+(w-u)*(h-v)-area)


def groups(rows):
    """Exact tracks first. Only merge nearby untracked boxes or same-frame duplicates."""
    tracks, recent, result = {}, {}, []
    for d in sorted(rows, key=lambda r: (r["video_timestamp_s"], r["detection_id"])):
        key = d["drive_id"], d["class_name"]
        track = d["track_id"]
        bucket = tracks.get((*key, str(track))) if track is not None else None
        active = recent[key] = [g for g in recent.get(key, [])
                                if d["video_timestamp_s"]-g[-1]["video_timestamp_s"] <= POLICY["merge_seconds"]]
        if bucket is None and key[1] == "D40":
            for g in reversed(active):
                last = g[-1]
                same = last["frame_id"] == d["frame_id"]
                if not same and track is not None and last["track_id"] is not None:
                    continue
                if (abs(last["distance_m"]-d["distance_m"]) <= POLICY["merge_metres"]
                        and overlap(last["bbox_xyxy"], d["bbox_xyxy"]) >= (.6 if same else .3)):
                    bucket = g
                    break
        if bucket is None:
            bucket = []
            result.append(bucket)
        if not any(g is bucket for g in active):
            active.append(bucket)
        bucket.append(d)
        if track is not None:
            tracks[(*key, str(track))] = bucket
    return result


def advisory(s):
    if s["condition"] == "Critical":
        return None, "Avoid this section where possible. Arrange urgent inspection."
    if not s["sufficient"] or s["partial"]:
        return None, "GPS or inspection coverage is insufficient for this section."
    if not s["defects"]:
        return None, "No scored hazards. A missed hazard remains possible."
    if not s["posted_limit_kmh"]:
        return None, "Posted speed limit unknown."
    if any(not c["evidence"] or c["confidence"] < POLICY["minimum_confidence"]
           for c in s["contributors"]):
        return None, "Missing image evidence or uncertain detection."
    caps = (POLICY["mock_caps_kmh"] if s["is_mock"] else
            POLICY["validated_drive_caps_kmh"].get(s["drive_id"], {}))
    rule = "multiple_potholes" if s["potholes"] >= 2 else s["condition"]
    values = [caps.get(s["condition"]), caps.get(rule)]
    if any(type(n) is not int or n <= 0 for n in values):
        return None, "No locally validated advisory policy for this drive."
    speed = min(*values, s["posted_limit_kmh"])
    return speed, (f"{s['condition']} condition, {s['potholes']} pothole(s). "
                   f"Policy cap {min(values)} km/h, posted limit {s['posted_limit_kmh']} km/h.")


def rank(segments, detections):
    lookup = {s["segment_id"]: s for s in segments}
    for s in segments:
        s.update(observations=0, defects=0, potholes=0, priority_score=0., score=0., rank=None,
                 contributors=[], partial=s["end_m"]-s["start_m"] < 99.999)
    for d in detections:
        s = lookup[d["segment_id"]]
        s["observations"] += 1
        if d.get("gps_quality") is not None and s["gps_quality"] is not None:
            s["gps_quality"] = min(s["gps_quality"], d["gps_quality"])
    for s in segments:
        s["sufficient"] = ((s["gps_quality"] or 0) >= POLICY["minimum_gps_quality"]
                           and (s["coverage"] or 0) >= POLICY["minimum_coverage"])
    for group in groups(detections):
        best = max(group, key=lambda d: d["confidence"])
        s = lookup[best["segment_id"]]
        evidence = any(d.get("has_evidence") for d in group)
        repeat = len({d["frame_id"] for d in group}) > 1
        value = WEIGHTS[best["class_name"]]*best["confidence"]
        s["score"] += value
        value *= 1 + POLICY["repeat_bonus"]*repeat
        value *= 1 if evidence else POLICY["missing_image_factor"]
        value *= 1 if s["sufficient"] else 1 + POLICY["uncertainty_bonus"]
        s["contributors"].append(dict(detection_id=best["detection_id"], class_name=best["class_name"],
                                      confidence=best["confidence"], evidence=evidence,
                                      points=round(value,3), observations=[d["detection_id"] for d in group]))
        s["priority_score"] += value
        s["defects"] += 1
        s["potholes"] += int(best["class_name"] == "D40")
    ordered = sorted(segments, key=lambda s: (-round(s["priority_score"], 3), s["segment_id"]))
    previous = None
    for i, s in enumerate(ordered, 1):
        s["score"] = round(s["score"], 3)
        score = s["priority_score"] = round(s["priority_score"], 3)
        s["status"] = ("Damage detected" if s["observations"] else
                       "Inspected, no detections" if s["sufficient"] else "Insufficient data")
        s["condition"], s["priority"] = (
            ("Critical", "Urgent") if score >= POLICY["critical"] else
            ("Poor", "High") if score >= POLICY["poor"] else
            ("Fair", "Medium") if s["defects"] else
            ("Adjacent track", "Review") if s["observations"] else
            ("No detections", "Unranked") if s["sufficient"] else ("Unknown", "Review"))
        if score:
            if score != previous:
                current = i
            s["rank"] = current
        previous = score
        s["advisory_kmh"], s["advisory_reason"] = advisory(s)
        s["advisory_notice"] = "Provisional advisory only. No legal authority or guarantee of safety."
    return ordered
