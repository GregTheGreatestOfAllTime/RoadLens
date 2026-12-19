"""Road-mask checks, sparse frame association and auditable track decisions."""
import hashlib
import math
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np

MASK = Path(__file__).resolve().parents[1] / "data/raw/yolop-320.onnx"
SHA256 = "86d6e8b6dfdef195c061e9bcad82d9487bb5ee1ac4a1cf9a3dc4736657a07369"


class RoadMask:
    def __init__(self, path=MASK):
        import onnxruntime as ort
        if hashlib.sha256(path.read_bytes()).hexdigest() != SHA256:
            raise ValueError("Unexpected YOLOP weights. See docs/reliability.md")
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = opts.inter_op_num_threads = 1
        self.model = ort.InferenceSession(str(path), opts, providers=["CPUExecutionProvider"])

    def __call__(self, image):
        h, w = image.shape[:2]
        scale = 320 / max(w, h)
        width, height = max(1, round(w * scale)), max(1, round(h * scale))
        x, y = (320-width)//2, (320-height)//2
        rgb = np.full((320, 320, 3), 114, np.float32)
        rgb[y:y+height, x:x+width] = cv2.resize(image, (width, height))[:, :, ::-1]
        rgb = (rgb / 255 - [.485, .456, .406]) / [.229, .224, .225]
        tensor = np.ascontiguousarray(rgb.transpose(2, 0, 1)[None], dtype=np.float32)
        scores, = self.model.run(["drive_area_seg"], {"images": tensor})
        mask = scores[0].argmax(0)[y:y+height, x:x+width].astype("uint8")
        if not .02 < mask.mean() < .85:
            return None
        return cv2.resize(mask, (w, h), interpolation=cv2.INTER_NEAREST)


def visibility(image):
    gray = cv2.cvtColor(cv2.resize(image, (320, 180)), cv2.COLOR_BGR2GRAY)
    road = gray[90:162, 48:272]
    if road.mean() < 55 or np.median(gray[:70]) < 55:
        return "dark", .55
    if road.std() < 12 or road.mean() > 215:
        return "low_contrast", .65
    return "normal", 1.


def describe(image, mask, coords, light="normal"):
    h, w = image.shape[:2]
    x, y, right, bottom = map(int, coords)
    x, y = max(0, min(w-1, x)), max(0, min(h-1, y))
    right, bottom = min(w, max(right, x+1)), min(h, max(bottom, y+1))
    patch = image[y:bottom, x:right]
    gray = cv2.cvtColor(cv2.resize(patch, (16, 16)), cv2.COLOR_BGR2GRAY)
    overlap = float(mask[y:bottom, x:right].mean()) if mask is not None else None
    flags = []
    if bottom < .30*h or y > .94*h:
        flags.append("outside_view")
    if overlap is not None and overlap < .15:
        flags.append("off_road")
    if (gray >= 240).mean() > .25:
        flags.append("glare")
    if light == "dark" and bottom >= .98*h and (right-x) < .05*w:
        flags.append("edge_reflection_risk")
    return dict(x1=x, y1=y, x2=right, y2=bottom, road_fraction=overlap,
                area_fraction=patch.shape[0]*patch.shape[1]/(w*h),
                flags="|".join(flags), _patch=gray)


def similarity(a, b):
    """Require spatial overlap or close projected centres plus similar appearance."""
    width = min(a["x2"], b["x2"]) - max(a["x1"], b["x1"])
    height = min(a["y2"], b["y2"]) - max(a["y1"], b["y1"])
    inter = max(width, 0) * max(height, 0)
    areas = [(p["x2"]-p["x1"])*(p["y2"]-p["y1"]) for p in (a, b)]
    iou = inter / (sum(areas)-inter)
    if min(areas) < .2*max(areas):
        return 0
    dx, dy = [abs(a[k+"1"]+a[k+"2"]-b[k+"1"]-b[k+"2"]) /
              (a[k+"2"]-a[k+"1"]+b[k+"2"]-b[k+"1"]) for k in "xy"]
    if dx > .55 or dy > 1.25:
        return 0
    appearance = 1 - float(cv2.absdiff(a["_patch"], b["_patch"]).mean()) / 100
    if appearance < .55 or (iou < .1 and appearance < .82):
        return 0
    return (iou + appearance) / 2


class SparseTracks:
    def __init__(self):
        self.previous = []
        self.counter = 0

    def assign(self, rows):
        pairs = []
        for i, a in enumerate(self.previous):
            for j, b in enumerate(rows):
                if (a["class_name"] != b["class_name"] or not a["leg"] or a["leg"] != b["leg"]
                        or not 0 < b["time_s"] - a["time_s"] <= 2
                        or abs(a["distance_m"] - b["distance_m"]) > 20):
                    continue
                score = similarity(a, b)
                if score > 0:
                    pairs.append((score, i, j))
        used = set()
        for score, i, j in sorted(pairs, reverse=True):
            if i not in used and not rows[j].get("track_id"):
                rows[j]["track_id"] = self.previous[i]["track_id"]
                used.add(i)
        for row in rows:
            if not row.get("track_id"):
                self.counter += 1
                row["track_id"] = f"S{self.counter:06}"
        self.previous = rows


def classify(rows):
    groups = defaultdict(list)
    for row in rows:
        groups[row["track_id"]].append(row)
    best = {}
    for key, group in groups.items():
        valid = [r for r in group if r["segment_id"] and not r["flags"]]
        winner = max(valid or group, key=lambda r: r["confidence"])
        span = max((abs(r["distance_m"] - winner["distance_m"]) for r in valid), default=0)
        status = "unverified"
        reason = "needs_repeat"
        if not valid:
            status = "rejected" if all(r["flags"] for r in group) else "unverified"
            reason = winner["flags"] or "missing_gps"
        elif len(valid) >= 2:
            if span < 2:
                reason = "stationary"
            elif winner["confidence"] < .4:
                reason = "weak_confidence"
            elif winner["visibility"] != "normal" and winner["confidence"] < .65:
                reason = "low_visibility"
            elif winner["road_fraction"] is not None and winner["road_fraction"] < .5:
                reason = "uncertain_road"
            else:
                status, reason = "confirmed", "repeated_in_motion"
        for row in group:
            if row["flags"]:
                row.update(status="rejected", reason=row["flags"])
            elif not row["segment_id"]:
                row.update(status="unverified", reason="missing_gps")
            elif row is winner:
                row.update(status=status, reason=reason)
            else:
                row.update(status="duplicate", reason="same_track")
        # Saturate at 2% of the image. Apparent area is a proxy, not physical size.
        area = .5 + .5 * min(1, math.sqrt(winner["area_fraction"] / .02))
        road = winner["road_fraction"]
        reliability = .75 if road is None else .5 + .5*road
        weighted = winner["score"] * area * reliability * winner["visibility_weight"]
        surface = winner["status"] == "confirmed" and winner["class_name"] != "D44"
        best[key] = dict(winner, sightings=len(group), usable=len(valid),
                         surface_score=round(weighted, 6) if surface else 0)
    return best
