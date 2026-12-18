# GPS-linked video audits

## One-command workflow

After installing dependencies and fetching the model, run this from the repository root.

```bash
python -m src.audit drive.mp4 fixes.csv data/processed/my-drive --interval 0.25 --tolerance 0.75
```

The dashboard runs the same pipeline. Start it with `python -m streamlit run app.py`.
The default sample rate is four per second for tracking. Use `--video-start` for
absolute times. Add `--synthetic` for the generated fixture. Each run stores
input crops, annotated JPEGs, reports and a map locally. The dashboard also
retains uploaded files under `data/processed/`. Use a trusted local machine.

The image score uses the existing weights and YOLO11s confidence threshold of 0.25.
ByteTrack associates boxes separately for each class, using box overlap without
confidence fusion. It resets on GPS leg changes and sampling gaps over 1.5 s.
Sparse sampling, camera motion and occlusion can split or merge tracks.

- `hazards.csv` contains the highest-confidence observation of each track, including provisional singletons.
- `segments.csv` retains the original mean-based rank. The second ranking, `track_rank`, sorts the sum of one weighted score per mapped track. A track crossing a boundary contributes only to the segment of its strongest observation.
- `route_span_m` measures GPS path length within the segment. A partial span is flagged. Neither ranking corrects for unequal coverage. Inspect the annotated frames before drawing conclusions.
- The map shows all mapped detection observations. A track can appear at several camera positions. GPS does not measure the defect's exact location.

## Indian road samples

Source — [ThirdEye Labs Indian Road Driving Dataset](https://huggingface.co/datasets/addu1209/indian-road-dataset),
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Save these two files
in `data/raw/` with their original filenames (about 368 MB total).

- [train-00000-of-00646.tar](https://huggingface.co/datasets/addu1209/indian-road-dataset/resolve/main/data/train-00000-of-00646.tar)
- [gps_tracks.json](https://huggingface.co/datasets/addu1209/indian-road-dataset/resolve/main/gps/gps_tracks.json)

```bash
python examples/india_drives.py
python -m streamlit run app.py --server.address 127.0.0.1
```

Select **Chandigarh**, **Delhi** or **Panipat** in the sidebar. For command-line processing use
a fresh output directory for each run.

```bash
python -m src.audit data/processed/chandigarh/drive.mp4 data/processed/chandigarh/gps.csv data/processed/chandigarh-report --interval 1 --tolerance 0.05
python -m src.audit data/processed/delhi/drive.mp4 data/processed/delhi/gps.csv data/processed/delhi-report --interval 1 --tolerance 0.05
python -m src.audit data/processed/panipat/drive.mp4 data/processed/panipat/gps.csv data/processed/panipat-report --interval 1 --tolerance 0.05
```

Each example uses consecutive JPEG frames from one clip re-encoded at the
published one-frame-per-second cadence. The converter pairs the first frame
with the first recorded fix for that clip and converts GPS milliseconds to
elapsed seconds. It rejects missing frames or irregular GPS intervals.
This verifies frame order and coordinate association under the assumed start
alignment. The original video clock offset cannot be measured from the JPEGs.

| Indian route | Frames matched | GPS distance | Segments including partial | Box observations | Estimated tracks |
| --- | ---: | ---: | ---: | ---: | ---: |
| Chandigarh area | 60/60 | 706.1 m | 8 | 25 | 25 |
| Delhi | 60/60 | 557.9 m | 6 | 36 | 29 |
| Panipat, Haryana at night | 60/60 | 552.3 m | 6 | 18 | 15 |

These urban examples exercise the pipeline. At 1 fps, tracking can miss repeated
sightings. Damage accuracy, rural generalisation and priority agreement require
separate validation. Retain the ThirdEye Labs credit and licence with exported material.

## Panipat night review

The source contains two identical positions per timestamp. The converter keeps one fix per second and rejects conflicting coordinates. To inspect a suspected false positive, select segment `L001-S00001` and frame `frame_000000015`. Compare frames 14 and 16.

| Prediction | Confidence | Score contribution | Review |
| --- | ---: | ---: | --- |
| D20 alligator cracking | 0.623 | 2.492 | Glare obscures the pavement. An interconnected crack pattern is difficult to verify. |
| D44 white-line deterioration | 0.344 | 1.031 | The bright streak at the lower left may be a windshield reflection. |

Using full-precision confidences, the two predictions contributed about 3.524 points, or 34% of this segment's 10.316 track score. Neither class appears in the adjacent sampled frames. At 1 fps a real defect may be visible only once, so this alone cannot establish a false alarm. Both observations remain in the baseline and require independent review.

## Independent modules

Run from the repository root with Python 3.11 or newer. Install dependencies with
`python -m pip install -r requirements.txt`. For GPS extraction alone, install only
`av` and `Pillow`. The detector and its class configuration are unchanged.

## Check synchronisation before inference

The local fixture uses 12 notebook image crops, each held for one second, with a
**synthetic** northbound track unrelated to the image locations. The generated
files stay under ignored `data/processed/`. Use a fresh run directory each time.

```bash
python examples/make_sample.py
python src/video_gps.py data/processed/sample/sample.mp4 data/processed/sample/gps.csv data/processed/run
```

Check `frames.csv` first. Expect 12 rows and 11 matches at +0.1 s. The 4 s
frame has no usable fix. At 5 s, the matched position is 12.98095, 80.23,
approximately 105.6 m from the start, in segment L001-S00002.

## Score and map

Fetch the tracked checkpoint with `git lfs pull` if necessary.

```bash
python src/predict.py --model models/best.pt --source data/processed/run/frames --output data/processed/run/scores.csv --device cpu
python src/segment_report.py data/processed/run --synthetic
python -m unittest discover -s tests -v
```

| File | Contents |
| --- | --- |
| frames/ | JPEGs named by zero-based source frame index |
| frames.csv | Frame ID, elapsed presentation time, GPS time relative to video start, signed GPS minus video offset, coordinates, leg, distance and segment |
| route.csv | Valid route fixes within sampled coverage, including matched endpoints |
| scores.csv | Existing predictor output, joined by image ID independently of row order |
| audit.csv | Frame metadata, pipe-separated class names, per-class counts, total observations, image score and segment mean |
| segments.csv | Descending mean image score, sample count and total observations per sampled segment |
| map.html | Open in a browser with internet access for Leaflet and OpenStreetMap tiles. Hover red markers for detections. |

## Use a real recording

Supply a UTF-8 CSV with decimal-degree coordinates and timestamps in seconds
relative to the first frame, Unix seconds, or timezone-aware ISO 8601.
For absolute timestamps set `--video-start` to the GPS clock at the first
displayed frame. For a clip beginning 15 seconds into a relative track, use
`--video-start 15`. Convert millisecond timestamps to seconds first.

```csv
timestamp,latitude,longitude
2026-12-18T08:00:00.100+05:30,12.98000,80.23000
2026-12-18T08:00:01.100+05:30,12.98019,80.23000
```

```bash
python src/video_gps.py drive.mp4 fixes.csv data/processed/drive --video-start 2026-12-18T08:00:00+05:30 --interval 1 --tolerance 0.75 --gap 3 --length 100
```

Repeat the scoring commands using the new directory and omit `--synthetic`.
Keep GPS files private. Map tile requests can reveal the viewed area.

- Sample the first frame at or after each interval using presentation timestamps. Missing time slots do not duplicate frames.
- Sort valid fixes, reject conflicting duplicates and prefer the earlier fix on ties. Beyond tolerance, keep the frame and score but leave location and segment blank. A consistent offset suggests checking the start time. Clock drift is not corrected automatically.
- Accumulate great-circle distances along the complete GPS log starting at its first valid fix. Each gap over 3 seconds starts a new leg and resets distance. GPS jitter and short gaps can shift boundaries. Coordinates describe the camera position.
- Average image scores within each sampled segment, including zeroes. Ties use segment ID. Short segments and slow traffic can skew comparisons. Review frame counts and evidence before prioritising work.
