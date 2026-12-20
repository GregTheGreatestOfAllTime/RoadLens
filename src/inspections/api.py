"""Local REST API for RoadLens. Run with uvicorn src.inspections.api:app."""
import json
import os
import sqlite3
from contextlib import closing
from pathlib import Path

from fastapi import APIRouter, FastAPI, HTTPException
from fastapi.responses import FileResponse

from .domain import CLASSES, ROOT, Defect, Detection, Drive, locate, rank, sections

HOME = ROOT / "data/processed/inspections"
SCHEMA = """
CREATE TABLE IF NOT EXISTS drives (
  drive_id TEXT PRIMARY KEY, name TEXT NOT NULL, is_mock INTEGER NOT NULL,
  length_m REAL NOT NULL, created_at TEXT DEFAULT CURRENT_TIMESTAMP
);
CREATE TABLE IF NOT EXISTS segments (
  segment_id TEXT PRIMARY KEY, drive_id TEXT NOT NULL REFERENCES drives,
  start_m REAL NOT NULL, end_m REAL NOT NULL, route TEXT NOT NULL,
  UNIQUE(drive_id,start_m), UNIQUE(drive_id,segment_id)
);
CREATE TABLE IF NOT EXISTS evidence (
  evidence_path TEXT PRIMARY KEY
);
CREATE TABLE IF NOT EXISTS detections (
  detection_id TEXT PRIMARY KEY, drive_id TEXT NOT NULL, segment_id TEXT NOT NULL,
  frame_id TEXT NOT NULL, video_timestamp_s REAL NOT NULL, track_id TEXT,
  class_name TEXT NOT NULL, confidence REAL NOT NULL CHECK(confidence BETWEEN 0 AND 1),
  bbox_xyxy TEXT NOT NULL, latitude REAL NOT NULL, longitude REAL NOT NULL,
  distance_m REAL NOT NULL, evidence_path TEXT REFERENCES evidence,
  FOREIGN KEY(drive_id, segment_id) REFERENCES segments(drive_id, segment_id)
);
CREATE INDEX IF NOT EXISTS by_drive_class ON detections(drive_id,class_name);
CREATE INDEX IF NOT EXISTS by_segment ON detections(segment_id);
"""


def connect(db):
    connection = sqlite3.connect(db, timeout=10)
    connection.row_factory = sqlite3.Row
    connection.execute("PRAGMA foreign_keys=ON")
    return connection


def load_segments(db, drive_id):
    rows = db.execute("SELECT * FROM segments WHERE (? IS NULL OR drive_id=?) ORDER BY drive_id,start_m",
                      (drive_id, drive_id))
    result = [dict(row, route=json.loads(row["route"])) for row in rows]
    if drive_id and not result:
        raise HTTPException(404, "Unknown drive")
    return result


def decode(row):
    if row is None:
        raise HTTPException(404, "Unknown detection")
    return dict(row, bbox_xyxy=json.loads(row["bbox_xyxy"]), class_id=CLASSES[row["class_name"]])


def find(db, drive_id=None, class_name=None, segment_id=None):
    rows = db.execute("""SELECT * FROM detections WHERE (? IS NULL OR drive_id=?)
                      AND (? IS NULL OR class_name=?) AND (? IS NULL OR segment_id=?)
                      ORDER BY drive_id,video_timestamp_s,detection_id""",
                      (drive_id, drive_id, class_name, class_name, segment_id, segment_id))
    return [decode(row) for row in rows]


def create_app(database=None, evidence_dir=None):
    path = Path(database or os.getenv("ROADLENS_DB", HOME / "roadlens.sqlite3"))
    root = Path(evidence_dir or os.getenv("ROADLENS_EVIDENCE", HOME / "evidence")).resolve()
    path.parent.mkdir(parents=True, exist_ok=True)
    with closing(connect(path)) as db:
        db.executescript(SCHEMA)
    app = FastAPI(title="RoadLens inspections", version="1.0")
    api = APIRouter(prefix="/api/v1")

    @api.post("/drives", status_code=201)
    def create_drive(drive: Drive):
        try:
            spans = list(sections(drive.route))
            with closing(connect(path)) as db, db:
                db.execute("INSERT INTO drives(drive_id,name,is_mock,length_m) VALUES(?,?,?,?)",
                           (drive.drive_id, drive.name, drive.is_mock, spans[-1][1]))
                db.executemany("INSERT INTO segments VALUES(?,?,?,?,?)",
                               [(f"{drive.drive_id}-S{i:05}", drive.drive_id, start, end, json.dumps(points))
                                for i, (start, end, points) in enumerate(spans, 1)])
        except ValueError as exc:
            raise HTTPException(422, str(exc)) from exc
        except sqlite3.IntegrityError as exc:
            raise HTTPException(409, "Drive ID already exists") from exc
        return {"drive_id": drive.drive_id, "segments": len(spans), "length_m": spans[-1][1]}

    @api.get("/drives")
    def drives():
        with closing(connect(path)) as db:
            return [dict(row, is_mock=bool(row["is_mock"])) for row in db.execute(
                "SELECT * FROM drives ORDER BY created_at DESC,drive_id")]

    @api.post("/detections", status_code=201)
    def ingest(payload: Detection | list[Detection]):
        items = payload if isinstance(payload, list) else [payload]
        if not 1 <= len(items) <= 1000:
            raise HTTPException(422, "Send 1 to 1000 detections")
        cache, saved = {}, []
        try:
            with closing(connect(path)) as db, db:
                for item in items:
                    if item.drive_id not in cache:
                        cache[item.drive_id] = load_segments(db, item.drive_id)
                    distance, segment = locate(item, cache[item.drive_id])
                    if item.evidence_path:
                        db.execute("INSERT OR IGNORE INTO evidence VALUES(?)", (item.evidence_path,))
                    db.execute("""INSERT INTO detections
                        (detection_id, drive_id, segment_id, frame_id, video_timestamp_s, track_id,
                         class_name, confidence, bbox_xyxy, latitude, longitude, distance_m, evidence_path)
                        VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?)""",
                               (item.detection_id, item.drive_id, segment, item.frame_id,
                                item.video_timestamp_s, item.track_id, item.class_name, item.confidence,
                                json.dumps(item.bbox_xyxy), item.latitude, item.longitude,
                                distance, item.evidence_path))
                    saved.append(dict(detection_id=item.detection_id, segment_id=segment, distance_m=distance))
        except ValueError as exc:
            raise HTTPException(422, str(exc)) from exc
        except sqlite3.IntegrityError as exc:
            raise HTTPException(409, "Duplicate detection ID. Batch rolled back.") from exc
        return saved

    @api.get("/detections")
    def detections(drive_id: str | None = None, class_name: Defect | None = None,
                   segment_id: str | None = None):
        with closing(connect(path)) as db:
            return find(db, drive_id, class_name, segment_id)

    @api.get("/detections/{detection_id}")
    def detail(detection_id: str):
        with closing(connect(path)) as db:
            return decode(db.execute("SELECT * FROM detections WHERE detection_id=?",
                                     (detection_id,)).fetchone())

    @api.get("/detections/{detection_id}/evidence")
    def evidence(detection_id: str):
        name = detail(detection_id)["evidence_path"]
        image = (root / name).resolve() if name else None
        if not image or not image.is_relative_to(root) or not image.is_file():
            raise HTTPException(404, "Evidence image unavailable")
        return FileResponse(image, headers={"X-Content-Type-Options": "nosniff"})

    def snapshot(drive_id, class_name):
        with closing(connect(path)) as db:
            db.execute("BEGIN")
            segments = load_segments(db, drive_id)
            observations = find(db, drive_id, class_name)
        return rank(segments, observations), observations

    @api.get("/segments")
    def segments(drive_id: str | None = None, class_name: Defect | None = None):
        return snapshot(drive_id, class_name)[0]

    @api.get("/segments/{segment_id}")
    def segment_detail(segment_id: str, drive_id: str | None = None, class_name: Defect | None = None):
        scores, observations = snapshot(drive_id, class_name)
        for segment in scores:
            if segment["segment_id"] == segment_id:
                return dict(segment, detections=[d for d in observations if d["segment_id"] == segment_id])
        raise HTTPException(404, "Unknown segment")

    @api.get("/stats")
    def stats(drive_id: str | None = None, class_name: Defect | None = None):
        scores, observations = snapshot(drive_id, class_name)
        return dict(drives=len({s["drive_id"] for s in scores}), segments=len(scores),
                    distance_m=sum(s["end_m"]-s["start_m"] for s in scores),
                    high_priority=sum(s["priority"] == "High" for s in scores),
                    observations=len(observations), defects=sum(s["defects"] for s in scores),
                    by_class={c: sum(d["class_name"] == c for d in observations) for c in CLASSES})

    app.include_router(api)
    return app


app = create_app()
