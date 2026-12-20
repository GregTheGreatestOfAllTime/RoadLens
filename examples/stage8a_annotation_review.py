"""Local, append-only visual review tool for Stage 8A annotation QA.

Run ``python examples/stage8a_annotation_review.py serve`` to review candidates,
then ``python examples/stage8a_annotation_review.py finalize`` after review.
"""

from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any
from urllib.parse import urlparse

from PIL import Image


ROOT = Path(__file__).resolve().parents[1]
ZENODO_ROOT = ROOT / "data/external/road-damage-zenodo/unpacked/data"
IMAGE_ROOT = ZENODO_ROOT / "images"
YOLO_LABEL_ROOT = ZENODO_ROOT / "labels-YOLO"
SOURCE_CLASSES = {0: "pothole", 1: "crack", 2: "manhole"}
STAGE7_MANIFEST = ROOT / "results/datasets/stage7/dataset_split_manifest.csv"
CANDIDATE_CSV = (
    ROOT / "results/benchmarks/stage8-d40/annotation_review/"
    "unmatched_specialist_candidates.csv"
)
REVIEW_ROOT = ROOT / "results/benchmarks/stage8-d40/annotation_review"
DECISIONS_CSV = REVIEW_ROOT / "review_decisions.csv"
EXPECTED_CANDIDATES = 581
DECISIONS = {
    "confirmed_existing_annotation",
    "missing_ground_truth_annotation",
    "false_positive",
    "ambiguous_ignore",
}
DECISION_FIELDS = [
    "candidate_id",
    "image_id",
    "partition",
    "source_group",
    "confidence",
    "prediction_xyxy",
    "source_image_sha256",
    "source_annotation_sha256",
    "source_ground_truth_box_count",
    "decision",
    "manual_boxes_xyxy",
    "reviewer",
    "reviewed_at_utc",
]
REVIEW_LOCK = threading.Lock()


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _safe_image_path(image_id: str) -> Path:
    if Path(image_id).name != image_id or image_id in {"", ".", ".."}:
        raise ValueError(f"Image ID is not a filename: {image_id}")
    path = IMAGE_ROOT / image_id
    if path.resolve().parent != IMAGE_ROOT.resolve():
        raise ValueError(f"Image path escapes the dataset image directory: {image_id}")
    return path


def _source_label_path(image_id: str) -> Path:
    if Path(image_id).name != image_id or image_id in {"", ".", ".."}:
        raise ValueError(f"Image ID is not a filename: {image_id}")
    return YOLO_LABEL_ROOT / f"{Path(image_id).stem}.txt"


def _load_manifest() -> tuple[dict[str, dict[str, str]], set[str]]:
    if not STAGE7_MANIFEST.is_file():
        raise FileNotFoundError(f"Stage 7 split manifest missing: {STAGE7_MANIFEST}")
    split_by_image: dict[str, dict[str, str]] = {}
    locked_ids: set[str] = set()
    with STAGE7_MANIFEST.open(encoding="utf-8", newline="") as stream:
        for row in csv.DictReader(stream):
            if row["dataset_id"] != "zenodo_road_damage":
                continue
            image_id = row["image_id"]
            if image_id in split_by_image:
                raise ValueError(f"Duplicate image in Stage 7 split manifest: {image_id}")
            split_by_image[image_id] = row
            if row["partition"] == "locked_evaluation":
                locked_ids.add(image_id)
    if not locked_ids:
        raise ValueError("Stage 7 locked-evaluation IDs are missing; review is blocked.")
    return split_by_image, locked_ids


def _candidate_id(row: dict[str, str], order: int) -> str:
    payload = json.dumps(
        {
            "order": order,
            "image_id": row["image_id"],
            "partition": row["partition"],
            "confidence": row["confidence"],
            "prediction_xyxy": row["prediction_xyxy"],
        },
        sort_keys=True,
        separators=(",", ":"),
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:20]


def load_candidates() -> tuple[list[dict[str, Any]], dict[str, dict[str, str]], set[str]]:
    """Load confidence-sorted candidates and reject anything outside train/val."""
    split_by_image, locked_ids = _load_manifest()
    if not CANDIDATE_CSV.is_file():
        raise FileNotFoundError(f"Candidate list missing: {CANDIDATE_CSV}")
    with CANDIDATE_CSV.open(encoding="utf-8", newline="") as stream:
        source_rows = list(csv.DictReader(stream))
    for row in source_rows:
        image_id = row.get("image_id", "")
        if image_id in locked_ids:
            raise ValueError(f"Locked evaluation image appears in candidate file: {image_id}")
        source_split = split_by_image.get(image_id)
        if source_split is None or source_split["partition"] not in {"training", "validation"}:
            raise ValueError(f"Candidate is not in an allowed Stage 7 split: {image_id}")
        if row.get("partition") != source_split["partition"]:
            raise ValueError(f"Candidate split differs from Stage 7 manifest: {image_id}")
        if not _safe_image_path(image_id).is_file():
            raise FileNotFoundError(f"Candidate image missing: {image_id}")

    source_rows.sort(
        key=lambda row: (-float(row["confidence"]), row["image_id"], row["prediction_xyxy"])
    )
    candidates: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    for order, row in enumerate(source_rows):
        candidate_id = _candidate_id(row, order)
        if candidate_id in seen_ids:
            raise ValueError(f"Candidate ID collision: {candidate_id}")
        seen_ids.add(candidate_id)
        candidates.append({
            "candidate_id": candidate_id,
            "image_id": row["image_id"],
            "partition": row["partition"],
            "source_group": row["source_group"],
            "confidence": float(row["confidence"]),
            "prediction_xyxy": json.loads(row["prediction_xyxy"]),
            "source_d40_count": int(row["source_d40_count"]),
            "source_crack_count": int(row["source_crack_count"]),
            "source_manhole_count": int(row["source_manhole_count"]),
            "order": order,
        })
    if len(candidates) != EXPECTED_CANDIDATES:
        raise ValueError(
            f"Expected {EXPECTED_CANDIDATES} Stage 8 candidates, found {len(candidates)}."
        )
    return candidates, split_by_image, locked_ids


def _load_source_annotations(
    allowed_ids: set[str],
) -> tuple[dict[str, dict[str, Any]], dict[str, list[dict[str, Any]]]]:
    """Read only the requested train/validation images and per-image YOLO labels."""
    images_by_name: dict[str, dict[str, Any]] = {}
    formatted: dict[str, list[dict[str, Any]]] = {}
    for image_number, image_id in enumerate(sorted(allowed_ids), start=1):
        image_path = _safe_image_path(image_id)
        label_path = _source_label_path(image_id)
        if not label_path.is_file():
            raise FileNotFoundError(f"Zenodo source annotation missing: {label_path}")
        with Image.open(image_path) as image:
            width, height = image.size
        images_by_name[image_id] = {
            "id": image_number,
            "file_name": image_id,
            "width": width,
            "height": height,
        }
        records = []
        for line_number, line in enumerate(
            label_path.read_text(encoding="utf-8-sig").splitlines(), start=1
        ):
            if not line.strip():
                continue
            fields = line.split()
            if len(fields) != 5:
                raise ValueError(f"Malformed source annotation {label_path}:{line_number}")
            class_id = int(fields[0])
            cx, cy, normalized_width, normalized_height = map(float, fields[1:])
            if class_id not in SOURCE_CLASSES or not all(
                math.isfinite(value)
                for value in (cx, cy, normalized_width, normalized_height)
            ):
                raise ValueError(f"Invalid source annotation {label_path}:{line_number}")
            box_width, box_height = normalized_width * width, normalized_height * height
            center_x, center_y = cx * width, cy * height
            records.append({
                "class_id": class_id,
                "class_name": SOURCE_CLASSES[class_id],
                "xyxy": [
                    center_x - box_width / 2,
                    center_y - box_height / 2,
                    center_x + box_width / 2,
                    center_y + box_height / 2,
                ],
            })
        formatted[image_id] = records
    return images_by_name, formatted


def _latest_decisions() -> dict[str, dict[str, str]]:
    latest: dict[str, dict[str, str]] = {}
    if not DECISIONS_CSV.is_file():
        return latest
    with DECISIONS_CSV.open(encoding="utf-8", newline="") as stream:
        for row in csv.DictReader(stream):
            latest[row["candidate_id"]] = row
    return latest


def _validate_manual_boxes(
    boxes: Any,
    image_width: int,
    image_height: int,
) -> list[list[float]]:
    if not isinstance(boxes, list):
        raise ValueError("Manual boxes must be a list.")
    validated = []
    for box in boxes:
        if not isinstance(box, list) or len(box) != 4:
            raise ValueError("Each manual box must contain [x1, y1, x2, y2].")
        try:
            x1, y1, x2, y2 = (float(value) for value in box)
        except (TypeError, ValueError) as error:
            raise ValueError("Manual box coordinates must be numbers.") from error
        if not all(math.isfinite(value) for value in (x1, y1, x2, y2)):
            raise ValueError("Manual box coordinates must be finite.")
        if x1 < 0 or y1 < 0 or x2 > image_width or y2 > image_height:
            raise ValueError("Manual box must be within the original image bounds.")
        if x2 - x1 < 2 or y2 - y1 < 2:
            raise ValueError("Manual box must be at least 2 pixels wide and high.")
        validated.append([round(x1, 2), round(y1, 2), round(x2, 2), round(y2, 2)])
    return validated


def _append_decision(row: dict[str, Any]) -> None:
    REVIEW_ROOT.mkdir(parents=True, exist_ok=True)
    with REVIEW_LOCK:
        exists = DECISIONS_CSV.is_file()
        temporary = DECISIONS_CSV.with_suffix(".csv.tmp")
        previous_rows: list[dict[str, str]] = []
        if exists:
            with DECISIONS_CSV.open(encoding="utf-8", newline="") as stream:
                previous_rows = list(csv.DictReader(stream))
        with temporary.open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=DECISION_FIELDS)
            writer.writeheader()
            writer.writerows(previous_rows)
            writer.writerow(row)
            stream.flush()
            os.fsync(stream.fileno())
        temporary.replace(DECISIONS_CSV)


def _index_candidate(
    index: int,
    candidates: list[dict[str, Any]],
    locked_ids: set[str],
) -> dict[str, Any]:
    if index < 0 or index >= len(candidates):
        raise ValueError("Candidate index out of range.")
    candidate = candidates[index]
    if candidate["image_id"] in locked_ids:
        raise ValueError("Locked evaluation images are blocked from review.")
    return candidate


def _build_review_payload(
    index: int,
    candidates: list[dict[str, Any]],
    locked_ids: set[str],
    annotations: dict[str, list[dict[str, Any]]],
    by_image: dict[str, list[dict[str, Any]]],
    decisions: dict[str, dict[str, str]],
) -> dict[str, Any]:
    candidate = _index_candidate(index, candidates, locked_ids)
    image_id = candidate["image_id"]
    with Image.open(_safe_image_path(image_id)) as image:
        width, height = image.size
    return {
        **candidate,
        "width": width,
        "height": height,
        "image_url": f"/image/{index}",
        "ground_truth": annotations[image_id],
        "candidate_predictions": [
            {
                "candidate_id": item["candidate_id"],
                "confidence": item["confidence"],
                "xyxy": item["prediction_xyxy"],
            }
            for item in by_image[image_id]
        ],
        "review": decisions.get(candidate["candidate_id"]),
        "total_candidates": len(candidates),
        "reviewed_count": len(decisions),
    }


PAGE_HTML = r"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>RoadLens Stage 8A Annotation Review</title>
<style>
body{font:15px system-ui,sans-serif;margin:0;background:#111827;color:#e5e7eb}
header{padding:12px 20px;background:#030712;display:flex;justify-content:space-between;align-items:center}
main{max-width:1400px;margin:auto;padding:16px;display:grid;grid-template-columns:minmax(0,1fr) 320px;gap:16px}
.panel{background:#1f2937;border:1px solid #374151;border-radius:8px;padding:14px}
#stage{width:100%;min-height:300px;display:flex;align-items:center;justify-content:center;background:#030712;border-radius:6px;overflow:hidden}
canvas{max-width:100%;max-height:76vh;object-fit:contain;cursor:crosshair}
.meta{display:grid;grid-template-columns:1fr 1fr;gap:8px;margin:12px 0}
.meta div{background:#111827;padding:8px;border-radius:4px}
label{display:block;margin:10px 0 5px}
input,select,button{font:inherit;color:#f9fafb;background:#374151;border:1px solid #4b5563;border-radius:5px;padding:8px}
input,select{width:100%;box-sizing:border-box}
button{cursor:pointer}button:hover{background:#4b5563}
.buttons{display:flex;gap:6px;flex-wrap:wrap;margin-top:12px}
.buttons button{flex:1}
.legend{font-size:13px;line-height:1.9}
.swatch{display:inline-block;width:12px;height:12px;margin-right:6px}
.warning{color:#fbbf24;font-size:13px}
#status{min-height:24px;color:#93c5fd}
#manual-hint{display:none}
@media(max-width:850px){main{grid-template-columns:1fr}}
</style>
</head>
<body>
<header><strong>RoadLens · Stage 8A Annotation QA</strong><span id="progress">Loading…</span></header>
<main>
<section class="panel">
  <div id="stage"><canvas id="canvas"></canvas></div>
  <div class="meta">
    <div><b>Image ID</b><br><span id="image-id">—</span></div>
    <div><b>Split / group</b><br><span id="split">—</span></div>
    <div><b>Candidate</b><br><span id="candidate-position">—</span></div>
    <div><b>Prediction confidence</b><br><span id="confidence">—</span></div>
  </div>
  <div class="legend">
    <span class="swatch" style="background:#22c55e"></span>Existing pothole
    <span class="swatch" style="background:#f59e0b;margin-left:12px"></span>Existing crack/manhole
    <span class="swatch" style="background:#ec4899;margin-left:12px"></span>Specialist candidates
    <span class="swatch" style="background:#38bdf8;margin-left:12px"></span>Manually added box
  </div>
  <p id="manual-hint" class="warning">Draw one or more manual boxes around the missing pothole. Predictions are never copied into labels.</p>
  <div id="status"></div>
</section>
<aside class="panel">
  <label for="reviewer">Reviewer</label><input id="reviewer" placeholder="Name or initials">
  <label for="decision">Decision</label>
  <select id="decision">
    <option value="">Select a decision…</option>
    <option value="confirmed_existing_annotation">Confirmed existing annotation</option>
    <option value="missing_ground_truth_annotation">Missing ground-truth annotation</option>
    <option value="false_positive">False positive</option>
    <option value="ambiguous_ignore">Ambiguous / ignore</option>
  </select>
  <div class="buttons">
    <button id="prev">← Previous</button><button id="next">Next →</button>
  </div>
  <div class="buttons"><button id="undo-box">Remove last box</button><button id="clear-boxes">Clear manual boxes</button></div>
  <div class="buttons"><button id="save">Save decision</button></div>
  <p class="warning">Candidates are sorted by descending confidence. Train and validation only; locked evaluation IDs are blocked by the server.</p>
  <p>Use ← / → to navigate. For a missing annotation, choose that decision and draw a box before saving.</p>
  <div class="legend">The green/amber boxes are source annotations. Magenta boxes are model candidates. Blue boxes are only your manually drawn edits.</div>
</aside>
</main>
<script>
const canvas=document.getElementById("canvas"),ctx=canvas.getContext("2d");
let index=0,record=null,image=null,draft=[],drafts=new Map(),drawing=null;
function boxColor(name){return name==="pothole"?"#22c55e":"#f59e0b"}
function drawBox(box,color,label,width=2){
  const [x1,y1,x2,y2]=box;ctx.strokeStyle=color;ctx.lineWidth=width;ctx.strokeRect(x1,y1,x2-x1,y2-y1);
  if(label){ctx.font="14px sans-serif";const tw=ctx.measureText(label).width+8;ctx.fillStyle=color;ctx.fillRect(x1,Math.max(0,y1-19),tw,19);ctx.fillStyle="#111827";ctx.fillText(label,x1+4,Math.max(14,y1-5))}
}
function redraw(){
  if(!image||!record)return;
  ctx.clearRect(0,0,canvas.width,canvas.height);ctx.drawImage(image,0,0);
  for(const gt of record.ground_truth)drawBox(gt.xyxy,boxColor(gt.class_name),`GT ${gt.class_name}`);
  for(const prediction of record.candidate_predictions){
    const selected=prediction.candidate_id===record.candidate_id;
    drawBox(prediction.xyxy,selected?"#f43f5e":"#ec4899",
      `${selected?"SELECTED ":""}${(prediction.confidence*100).toFixed(1)}%`,selected?3:2);
  }
  for(const box of draft)drawBox(box,"#38bdf8","manual",3);
  if(drawing){const [x1,y1,x2,y2]=drawing;drawBox([x1,y1,x2,y2],"#38bdf8","manual",2)}
}
async function loadCandidate(){
  document.getElementById("status").textContent="Loading…";
  const response=await fetch(`/api/candidate/${index}`);if(!response.ok)throw Error(await response.text());
  record=await response.json();const review=record.review;
  draft=drafts.has(record.candidate_id)?drafts.get(record.candidate_id):
    (review?JSON.parse(review.manual_boxes_xyxy||"[]"):[]);
  image=new Image();image.onload=()=>{canvas.width=record.width;canvas.height=record.height;redraw()};
  image.src=record.image_url;
  document.getElementById("image-id").textContent=record.image_id;
  document.getElementById("split").textContent=`${record.partition} · ${record.source_group}`;
  document.getElementById("candidate-position").textContent=`${index+1} / ${record.total_candidates}`;
  document.getElementById("confidence").textContent=`${(record.confidence*100).toFixed(2)}%`;
  document.getElementById("decision").value=review?review.decision:"";
  document.getElementById("progress").textContent=`${record.reviewed_count} / ${record.total_candidates} reviewed`;
  document.getElementById("manual-hint").style.display=
    document.getElementById("decision").value==="missing_ground_truth_annotation"?"block":"none";
  document.getElementById("status").textContent=review?`Saved ${review.decision} by ${review.reviewer}`:"Not reviewed";
}
function canvasPoint(event){
  const r=canvas.getBoundingClientRect();return [
    Math.max(0,Math.min(record.width,(event.clientX-r.left)*record.width/r.width)),
    Math.max(0,Math.min(record.height,(event.clientY-r.top)*record.height/r.height))
  ];
}
canvas.addEventListener("pointerdown",event=>{
  if(document.getElementById("decision").value!=="missing_ground_truth_annotation")return;
  canvas.setPointerCapture(event.pointerId);const [x,y]=canvasPoint(event);drawing=[x,y,x,y];
});
canvas.addEventListener("pointermove",event=>{
  if(!drawing)return;const [x,y]=canvasPoint(event);drawing[2]=x;drawing[3]=y;redraw();
});
canvas.addEventListener("pointerup",()=>{
  if(!drawing)return;const [x1,y1,x2,y2]=drawing;drawing=null;
  if(Math.abs(x2-x1)>=2&&Math.abs(y2-y1)>=2)draft.push([Math.min(x1,x2),Math.min(y1,y2),Math.max(x1,x2),Math.max(y1,y2)]);
  drafts.set(record.candidate_id,draft);redraw();
});
document.getElementById("decision").addEventListener("change",event=>{
  document.getElementById("manual-hint").style.display=event.target.value==="missing_ground_truth_annotation"?"block":"none";
});
document.getElementById("undo-box").onclick=()=>{draft.pop();drafts.set(record.candidate_id,draft);redraw()};
document.getElementById("clear-boxes").onclick=()=>{draft=[];drafts.set(record.candidate_id,draft);redraw()};
async function navigate(delta){
  if(record)drafts.set(record.candidate_id,draft);
  index=Math.max(0,Math.min(record.total_candidates-1,index+delta));
  await loadCandidate();
}
document.getElementById("prev").onclick=()=>navigate(-1);
document.getElementById("next").onclick=()=>navigate(1);
document.getElementById("save").onclick=async()=>{
  const decision=document.getElementById("decision").value;
  if(!decision){alert("Select a decision first.");return}
  if(decision==="missing_ground_truth_annotation"&&!draft.length){alert("Draw at least one manual box. No prediction will be auto-added.");return}
  const body={candidate_id:record.candidate_id,decision,reviewer:document.getElementById("reviewer").value.trim(),manual_boxes_xyxy:draft};
  const response=await fetch("/api/review",{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify(body)});
  if(!response.ok){document.getElementById("status").textContent=await response.text();return}
  drafts.delete(record.candidate_id);await loadCandidate();
};
document.addEventListener("keydown",event=>{if(event.key==="ArrowLeft")navigate(-1);if(event.key==="ArrowRight")navigate(1)});
loadCandidate().catch(error=>{document.getElementById("status").textContent=error.message});
</script>
</body></html>"""


def create_handler(
    candidates: list[dict[str, Any]],
    locked_ids: set[str],
    annotations: dict[str, list[dict[str, Any]]],
) -> type[BaseHTTPRequestHandler]:
    by_image: dict[str, list[dict[str, Any]]] = {}
    for candidate in candidates:
        by_image.setdefault(candidate["image_id"], []).append(candidate)

    class ReviewHandler(BaseHTTPRequestHandler):
        server_version = "RoadLensStage8A/1.0"

        def _send(self, status: int, content: bytes, content_type: str) -> None:
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Length", str(len(content)))
            self.end_headers()
            self.wfile.write(content)

        def do_GET(self) -> None:
            parsed = urlparse(self.path)
            if parsed.path == "/":
                self._send(200, PAGE_HTML.encode("utf-8"), "text/html; charset=utf-8")
                return
            if parsed.path.startswith("/image/"):
                try:
                    index = int(parsed.path.rsplit("/", 1)[1])
                    candidate = _index_candidate(index, candidates, locked_ids)
                    image_path = _safe_image_path(candidate["image_id"])
                    self._send(200, image_path.read_bytes(), "image/jpeg")
                except (ValueError, OSError) as error:
                    self._send(404, str(error).encode(), "text/plain; charset=utf-8")
                return
            if parsed.path.startswith("/api/candidate/"):
                try:
                    index = int(parsed.path.rsplit("/", 1)[1])
                    payload = _build_review_payload(
                        index,
                        candidates,
                        locked_ids,
                        annotations,
                        by_image,
                        _latest_decisions(),
                    )
                    self._send(
                        200,
                        json.dumps(payload).encode("utf-8"),
                        "application/json; charset=utf-8",
                    )
                except (ValueError, OSError, KeyError) as error:
                    self._send(404, str(error).encode(), "text/plain; charset=utf-8")
                return
            if parsed.path == "/api/status":
                latest = _latest_decisions()
                payload = {
                    "total": len(candidates),
                    "reviewed": len(set(latest).intersection(
                        item["candidate_id"] for item in candidates
                    )),
                }
                self._send(200, json.dumps(payload).encode(), "application/json")
                return
            self._send(404, b"Not found", "text/plain; charset=utf-8")

        def do_POST(self) -> None:
            if urlparse(self.path).path != "/api/review":
                self._send(404, b"Not found", "text/plain; charset=utf-8")
                return
            try:
                size = int(self.headers.get("Content-Length", "0"))
                if size <= 0 or size > 1_000_000:
                    raise ValueError("Request body must be between 1 byte and 1 MB.")
                payload = json.loads(self.rfile.read(size))
                if not isinstance(payload, dict):
                    raise ValueError("Review payload must be a JSON object.")
                candidate_id = payload.get("candidate_id")
                candidate = next(
                    (item for item in candidates if item["candidate_id"] == candidate_id),
                    None,
                )
                if candidate is None:
                    raise ValueError("Unknown candidate ID.")
                if candidate["image_id"] in locked_ids:
                    raise ValueError("Locked evaluation images are blocked from review.")
                decision = payload.get("decision")
                if decision not in DECISIONS:
                    raise ValueError("Unsupported review decision.")
                reviewer = payload.get("reviewer", "").strip()
                if not reviewer or len(reviewer) > 120:
                    raise ValueError("Enter a reviewer name or initials (1–120 characters).")
                image_path = _safe_image_path(candidate["image_id"])
                with Image.open(image_path) as image:
                    width, height = image.size
                manual_boxes = _validate_manual_boxes(
                    payload.get("manual_boxes_xyxy", []), width, height
                )
                if decision == "missing_ground_truth_annotation" and not manual_boxes:
                    raise ValueError("Missing-label decisions require at least one manual box.")
                if decision != "missing_ground_truth_annotation" and manual_boxes:
                    raise ValueError("Manual boxes are only accepted for missing-label decisions.")
                row = {
                    "candidate_id": candidate["candidate_id"],
                    "image_id": candidate["image_id"],
                    "partition": candidate["partition"],
                    "source_group": candidate["source_group"],
                    "confidence": f"{candidate['confidence']:.6f}",
                    "prediction_xyxy": json.dumps(candidate["prediction_xyxy"]),
                    "source_image_sha256": _sha256(image_path),
                    "source_annotation_sha256": _sha256(
                        _source_label_path(candidate["image_id"])
                    ),
                    "source_ground_truth_box_count": len(annotations[candidate["image_id"]]),
                    "decision": decision,
                    "manual_boxes_xyxy": json.dumps(manual_boxes),
                    "reviewer": reviewer,
                    "reviewed_at_utc": datetime.now(timezone.utc).isoformat(),
                }
                _append_decision(row)
                self._send(200, b'{"saved":true}', "application/json")
            except (ValueError, OSError, json.JSONDecodeError) as error:
                self._send(400, str(error).encode(), "text/plain; charset=utf-8")

    return ReviewHandler


def serve(host: str, port: int) -> None:
    if host not in {"127.0.0.1", "localhost"}:
        raise ValueError("The review server must bind to localhost only.")
    candidates, split_by_image, locked_ids = load_candidates()
    allowed_ids = {
        item["image_id"] for item in candidates
        if split_by_image[item["image_id"]]["partition"] in {"training", "validation"}
    }
    _, annotations = _load_source_annotations(allowed_ids)
    server = ThreadingHTTPServer(
        (host, port),
        create_handler(candidates, locked_ids, annotations),
    )
    print(f"Reviewing {len(candidates)} candidates on http://{host}:{server.server_port}")
    print(f"Train/validation only; locked evaluation IDs blocked. Decisions: {DECISIONS_CSV}")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nReview server stopped.")
    finally:
        server.server_close()


def _load_review_state(
    candidates: list[dict[str, Any]],
    locked_ids: set[str],
) -> dict[str, dict[str, str]]:
    latest = _latest_decisions()
    candidate_by_id = {item["candidate_id"]: item for item in candidates}
    unknown_ids = set(latest) - set(candidate_by_id)
    if unknown_ids:
        raise ValueError(f"Review file contains candidates outside the current list: {sorted(unknown_ids)[:5]}")
    for candidate_id, row in latest.items():
        if row["image_id"] in locked_ids:
            raise ValueError("Review file contains a locked-evaluation image.")
        candidate = candidate_by_id[candidate_id]
        if row["image_id"] != candidate["image_id"] or row["partition"] != candidate["partition"]:
            raise ValueError(f"Review provenance mismatch for {candidate_id}.")
        if row["decision"] not in DECISIONS:
            raise ValueError(f"Invalid saved review decision for {candidate_id}.")
    pending = [
        item["candidate_id"] for item in candidates
        if item["candidate_id"] not in latest
    ]
    if pending:
        raise ValueError(
            f"{len(pending)} candidates have no recorded decision. "
            "Review every candidate before finalizing."
        )
    return latest


def _write_csv(path: Path, fields: list[str], rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def finalize_review() -> dict[str, Any]:
    candidates, split_by_image, locked_ids = load_candidates()
    latest = _load_review_state(candidates, locked_ids)
    image_hashes: dict[str, str] = {}
    for candidate in candidates:
        review = latest[candidate["candidate_id"]]
        image_id = candidate["image_id"]
        if image_id not in image_hashes:
            image_hashes[image_id] = _sha256(_safe_image_path(image_id))
        if review["source_image_sha256"] != image_hashes[image_id]:
            raise ValueError(f"Source image changed since review: {image_id}")
        if review["source_annotation_sha256"] != _sha256(_source_label_path(image_id)):
            raise ValueError(f"Source annotation changed since review: {image_id}")
    allowed_ids = {
        image_id for image_id, row in split_by_image.items()
        if row["partition"] in {"training", "validation"}
    }
    _, source_annotations = _load_source_annotations(allowed_ids)
    REVIEW_ROOT.mkdir(parents=True, exist_ok=True)

    additions_by_image: dict[str, list[list[float]]] = {}
    for candidate in candidates:
        review = latest[candidate["candidate_id"]]
        if review["decision"] != "missing_ground_truth_annotation":
            continue
        boxes = json.loads(review["manual_boxes_xyxy"])
        if not boxes:
            raise ValueError(f"Missing-label decision has no manual box: {candidate['candidate_id']}")
        additions_by_image.setdefault(candidate["image_id"], []).extend(boxes)

    updated_counts: dict[str, dict[str, int]] = {
        "training": {"pothole": 0, "crack": 0, "manhole": 0},
        "validation": {"pothole": 0, "crack": 0, "manhole": 0},
    }
    for image_id, records in source_annotations.items():
        partition = split_by_image[image_id]["partition"]
        for annotation in records:
            class_name = annotation["class_name"].casefold()
            if class_name in updated_counts[partition]:
                updated_counts[partition][class_name] += 1
    source_counts = {
        partition: counts.copy()
        for partition, counts in updated_counts.items()
    }
    for image_id, boxes in additions_by_image.items():
        partition = split_by_image[image_id]["partition"]
        updated_counts[partition]["pothole"] += len(boxes)

    image_records, _ = _load_source_annotations(allowed_ids)
    annotation_records: dict[str, list[dict[str, Any]]] = {
        image_id: [] for image_id in allowed_ids
    }
    for image_id, records in source_annotations.items():
        image = image_records[image_id]
        width, height = image["width"], image["height"]
        for record in records:
            x1, y1, x2, y2 = record["xyxy"]
            box_width, box_height = x2 - x1, y2 - y1
            annotation_records[image_id].append({
                "id": 0,
                "image_id": image["id"],
                "category_id": record["class_id"],
                "bbox": [x1, y1, box_width, box_height],
                "area": box_width * box_height,
                "iscrowd": 0,
            })
    next_annotation_id = max(
        (int(item["id"]) for records in annotation_records.values() for item in records),
        default=0,
    ) + 1
    for records in annotation_records.values():
        for record in records:
            record["id"] = next_annotation_id
            next_annotation_id += 1
    for image_id, boxes in additions_by_image.items():
        image_info = image_records[image_id]
        for x1, y1, x2, y2 in boxes:
            annotation_records[image_id].append({
                "id": next_annotation_id,
                "image_id": image_info["id"],
                "category_id": 0,
                "bbox": [round(x1, 2), round(y1, 2), round(x2 - x1, 2), round(y2 - y1, 2)],
                "area": round((x2 - x1) * (y2 - y1), 2),
                "iscrowd": 0,
                "stage8a_review_added": True,
            })
            next_annotation_id += 1

    for partition, output_name in (
        ("training", "corrected_train_annotations"),
        ("validation", "corrected_validation_annotations"),
    ):
        partition_ids = {
            image_id for image_id in allowed_ids
            if split_by_image[image_id]["partition"] == partition
        }
        partition_images = [
            image_records[image_id] for image_id in sorted(partition_ids)
        ]
        partition_annotations = [
            annotation
            for image_id in partition_ids
            for annotation in annotation_records[image_id]
        ]
        output = REVIEW_ROOT / output_name
        output.mkdir(parents=True, exist_ok=True)
        coco_output = {
            "info": {
                "description": f"RoadLens Stage 8A derived {partition} annotations",
                "source": "Stage 7 Zenodo per-image YOLO labels; originals not modified",
                "stage8a_additions_are_manual_only": True,
            },
            "licenses": [],
            "images": partition_images,
            "annotations": partition_annotations,
            "categories": [
                {"id": class_id, "name": class_name}
                for class_id, class_name in SOURCE_CLASSES.items()
            ],
        }
        (output / "annotations_coco.json").write_text(
            json.dumps(coco_output, indent=2) + "\n",
            encoding="utf-8",
        )
        yolo_dir = output / "labels-YOLO"
        yolo_dir.mkdir(exist_ok=True)
        category_ids = {class_id: class_id for class_id in SOURCE_CLASSES}
        for image in partition_images:
            lines = []
            width, height = int(image["width"]), int(image["height"])
            for annotation in annotation_records[image["file_name"]]:
                class_id = category_ids[int(annotation["category_id"])]
                x, y, box_width, box_height = map(float, annotation["bbox"])
                lines.append(
                    f"{class_id} {(x + box_width / 2) / width:.8f} "
                    f"{(y + box_height / 2) / height:.8f} "
                    f"{box_width / width:.8f} {box_height / height:.8f}"
                )
            (yolo_dir / f"{Path(image['file_name']).stem}.txt").write_text(
                "\n".join(lines) + ("\n" if lines else ""),
                encoding="utf-8",
            )

    decision_counts = {decision: 0 for decision in DECISIONS}
    for candidate in candidates:
        decision_counts[latest[candidate["candidate_id"]]["decision"]] += 1
    unresolved_rows = []
    for candidate in candidates:
        review = latest[candidate["candidate_id"]]
        if review["decision"] == "ambiguous_ignore":
            unresolved_rows.append({
                **candidate,
                "review_decision": review["decision"],
                "reviewer": review["reviewer"],
                "reviewed_at_utc": review["reviewed_at_utc"],
            })
    _write_csv(
        REVIEW_ROOT / "unresolved_candidates.csv",
        [
            "candidate_id", "image_id", "partition", "source_group", "confidence",
            "prediction_xyxy", "review_decision", "reviewer", "reviewed_at_utc",
        ],
        unresolved_rows,
    )
    _write_csv(
        REVIEW_ROOT / "updated_class_distribution.csv",
        ["partition", "class_name", "source_instances", "review_added_instances", "updated_instances"],
        [
            {
                "partition": partition,
                "class_name": class_name,
                "source_instances": source_counts[partition][class_name],
                "review_added_instances": (
                    sum(len(boxes) for image_id, boxes in additions_by_image.items()
                        if split_by_image[image_id]["partition"] == partition)
                    if class_name == "pothole" else 0
                ),
                "updated_instances": updated_counts[partition][class_name],
            }
            for partition in ("training", "validation")
            for class_name in ("pothole", "crack", "manhole")
        ],
    )

    summary = {
        "phase": "stage8a_annotation_review",
        "candidate_count": len(candidates),
        "reviewed_candidate_count": len(latest),
        "locked_evaluation_candidates": 0,
        "locked_evaluation_images_opened": 0,
        "decision_counts": decision_counts,
        "unresolved_candidate_count": len(unresolved_rows),
        "manual_boxes_added": sum(len(boxes) for boxes in additions_by_image.values()),
        "partition_candidate_counts": {
            partition: sum(item["partition"] == partition for item in candidates)
            for partition in ("training", "validation")
        },
        "split_assignments_changed": False,
        "model_predictions_automatically_added": False,
        "source_annotations_modified": False,
        "source_annotation_format": "Stage 7 per-image Zenodo YOLO labels; source XML/COCO files were not modified or used",
        "source_image_root": "data/external/road-damage-zenodo/unpacked/data/images",
        "review_decisions_csv": str(DECISIONS_CSV.relative_to(ROOT)),
        "corrected_train_annotations": "results/benchmarks/stage8-d40/annotation_review/corrected_train_annotations",
        "corrected_validation_annotations": "results/benchmarks/stage8-d40/annotation_review/corrected_validation_annotations",
        "unresolved_candidates_csv": "results/benchmarks/stage8-d40/annotation_review/unresolved_candidates.csv",
        "updated_class_distribution_csv": "results/benchmarks/stage8-d40/annotation_review/updated_class_distribution.csv",
        "training_started": False,
    }
    (REVIEW_ROOT / "annotation_review_summary.json").write_text(
        json.dumps(summary, indent=2) + "\n",
        encoding="utf-8",
    )
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)
    serve_parser = subparsers.add_parser("serve", help="Run the localhost review interface")
    serve_parser.add_argument("--host", default="127.0.0.1")
    serve_parser.add_argument("--port", type=int, default=8765)
    subparsers.add_parser("finalize", help="Generate derived annotations after all candidates are reviewed")
    args = parser.parse_args()
    if args.command == "serve":
        serve(args.host, args.port)
    else:
        summary = finalize_review()
        print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
