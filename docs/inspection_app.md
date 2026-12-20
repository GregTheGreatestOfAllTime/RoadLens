# Inspection app

This extends the Streamlit dashboard and Folium map from `detection-pipeline-v2`. FastAPI serves synchronized detections and SQLite stores inspection drives, route segments, detections and evidence references. The inspection view reads the REST API. The existing audit and weather tools are still in the sidebar.

## Run the mock dashboard

From the repository root in a Python 3.11 environment, run

```bash
python -m pip install -r requirements-app.txt
python -m examples.inspection_demo
```

Open [RoadLens](http://127.0.0.1:8518) and [API docs](http://127.0.0.1:8010/docs). Stop both with Ctrl+C.
Use `ROADLENS_DEMO_PORT` and `ROADLENS_UI_PORT` to change the ports. OpenStreetMap tiles require internet access and requests reveal the viewed region.

- The [mock fixture](../examples/inspection_mock.json) includes two synthetic Chennai routes and 20 observations across all six classes. Illustrations are generated locally. These are examples for the UI, with no measured field performance.
- Select Marina, then D40. Two observations remain. Select marker `marina-07` or use the observation picker to see 89% confidence. Select a segment row for its detections.
- The demo seeds missing IDs through the same endpoints on startup and stores data under `data/processed/inspections/demo-v2.sqlite3` and `demo-evidence/`. Keep the demo separate from real drives.

## Connect the detection pipeline

For an empty application database start the service and the existing dashboard in separate terminals.

```bash
python -m uvicorn src.inspections.api:app --host 127.0.0.1 --port 8000
python -m streamlit run app.py --server.address 127.0.0.1
```

Enable **Inspection dashboard** in the sidebar. The client defaults to `http://127.0.0.1:8000/api/v1`. Set `ROADLENS_API` for a different base URL. Keep the service on localhost. Authentication and multi-user deployment are outside this local milestone. The original inference workflow needs the full `requirements.txt` and model files.

The producer supplies a drive polyline in traversal order, then observations with synchronized GPS. The schema uses the existing detector's `class_name`, `confidence`, `bbox_xyxy` and optional `class_id` and `track_id`. Send the fields below without masks or other detector internals. See [OpenAPI](http://127.0.0.1:8000/openapi.json) for the machine-readable contract.

```python
import requests

api = "http://127.0.0.1:8000/api/v1"
drive = {
    "drive_id": "example-001", "name": "Integration check", "is_mock": True,
    "route": [[13.0561, 80.2823], [13.0584, 80.2831]],
}
requests.post(f"{api}/drives", json=drive, timeout=10).raise_for_status()
detection = {
    "detection_id": "example-001-f12-b1", "drive_id": "example-001",
    "frame_id": "frame_000012", "video_timestamp_s": 3.0,
    "class_name": "D40", "class_id": 4, "confidence": 0.91,
    "bbox_xyxy": [125, 230, 204, 295], "track_id": "T12",
    "latitude": 13.0565, "longitude": 80.28245,
    "evidence_path": "example-001/frame_000012.jpg",
}
requests.post(f"{api}/detections", json=[detection], timeout=10).raise_for_status()
```

- Use globally unique drive and detection IDs. Supported ID characters are letters, digits, underscore and hyphen. Boxes are pixel coordinates in left, top, right, bottom order. Confidence is between zero and one.
- Pass ordered latitude/longitude pairs in degrees. Break gaps over 5 km into separate drives. Optional `distance_m` is cumulative metres from the drive start and helps distinguish repeated visits or loops. Otherwise the backend projects the GPS fix to the nearest route edge. A mismatch above 50 m fails validation. The application never derives a camera clock offset.
- The producer writes JPEG, PNG or WebP files to the API machine under `data/processed/inspections/evidence/`. Supply a relative path using forward slashes or omit the field. Missing images return 404 while the detection remains available. Set `ROADLENS_EVIDENCE` and `ROADLENS_DB` to override the evidence root and SQLite file. Default database is `data/processed/inspections/roadlens.sqlite3`.
- Post one detection or an atomic batch of 1–1000. Unknown drives return 404, duplicate IDs return 409 and invalid input returns 422. Click **Refresh data** after ingestion.

| Method | Resource under /api/v1 | Result |
| --- | --- | --- |
| POST | /inspections | Save a drive and its detections together, including a drive with zero observations |
| POST, GET | /drives | Create or list drives |
| POST, GET | /detections | Save or list observations |
| GET | /detections/{id} | GPS, box, class, confidence, video time and evidence path |
| GET | /detections/{id}/evidence | Image bytes |
| GET | /segments | Ranked segments with route geometry and condition |
| GET | /segments/{id} | Segment and observations |
| GET | /stats | Drive count, distance, distinct defects, priorities and class counts |

Detection lists, segment queries and stats support `drive_id` and `class_name`. Detection lists also accept `segment_id`. Class filtering recalculates priority within the selected observations and keeps the full route visible.

## Inspect a recording

Install requirements.txt and the detector checkpoints. Run both services from the repository root with the same evidence directory. In **Inspect drive**, select a short video and a continuous GPX track with timestamped trkpt elements. Enter the video start in seconds relative to the first GPS fix. Leave the posted limit blank unless a single verified limit applies throughout. The sampler interpolates within continuous GPS legs. Split discontinuous tracks before upload. The app processes synchronously and keeps annotated images on disk. Use short clips within Streamlit's upload limit.

The default profile leaves P2 off. The optional profile requires the verified checkpoint specified by configs/detectors.stage9-p2.json. P2 supports D40 only. Records can include detector_source, model_sources, model_version and gps_quality. Uploaded versions use checkpoint hash prefixes. The standard profile remains usable without P2.

The drive payload accepts coverage and gps_quality between 0 and 1, posted_limit_kmh and one-based segment_coverage overrides. Uploaded GPS quality is the fraction of sampled frames matched, which does not measure positional accuracy. Coverage estimates the fraction of ten 10 m bins sampled per section. Partial tails use the same denominator. Inspected distance is an estimate. The map and downloadable CSV use all classes for segment assessments even when markers are filtered.

## How to interpret results

The API preserves raw observations and the legacy score. Priority points start with class weight times peak confidence per track. Untracked D40 boxes can merge within 2 seconds and 8 m when their overlap is at least 30% IoU, or 60% within one frame. This heuristic can miss or merge nearby defects. The highest confidence observation determines the assigned segment. Multiple frames add 10%, missing images reduce points by 15% and insufficient coverage adds 10% for review. Factors multiply. See [inspection policy](../configs/inspection_policy.json) and restart the API after edits.

Detected damage below 3 points is Fair, 3 to below 8 is Poor and 8 or above is Critical. Unscored segments distinguish insufficient data, no detections and tracks counted next door. Absence of detections cannot establish safety. Critical sections trigger an avoidance and inspection warning. Numeric examples are simulated. Real drives require validated_drive_caps_kmh keyed by drive ID with approved Fair, Poor and multiple_potholes caps. The service withholds a number without adequate coverage, confidence, evidence and a known posted limit. Never use these results as driving instructions.

Run the application checks with python -m unittest discover -s tests -p test_inspections.py and repeat with test_condition.py.
