# RoadLens | Dashcam road inspections

**IIT Madras Road Safety Hackathon 2027 · Software proof of concept**

[Run the sample](#4-setup-and-run) | [Check the results](#6-results) | [Inspection guide](docs/inspection_app.md)

## 1. Theme and problem

**Road safety and maintenance on Indian roads.** A dashcam can capture the same pothole in several consecutive frames. Counting each sighting separately can push a slow-moving stretch of traffic to the top of a maintenance list. Meanwhile, a gap in GPS coverage can make an uninspected stretch look clear.

RoadLens helps an inspector answer one question. **Which 100 metres should the crew check first, and what evidence supports that choice?**

## 2. Solution overview

Road inspectors upload dashcam footage and a timestamped GPS track. RoadLens maps likely defects, groups repeat sightings and ranks road sections. A supervisor can open an evidence frame, check the contributing defects and download a CSV for field review.

In the included sample, two simulated Chennai drives contain 20 observations. The first 100 m of Marina ranks first. Its pothole and alligator crack contribute 8.18 inspection points.

## 3. How it works

| Step | What RoadLens does | Implementation |
|---|---|---|
| Synchronise | Samples the video at a chosen interval and matches frame times with GPX fixes using the supplied start offset. | [Video and GPS](src/video_gps.py) |
| Detect | Combines YOLO11s, RDD and pothole predictions for six classes. The optional P2 specialist only contributes D40 and is off by default. | [Detector configuration](configs/detectors.json) |
| Record | Stores coordinates, timestamps, boxes, confidence, model provenance and evidence paths through FastAPI and SQLite. | [Inspection API](src/inspections/api.py) |
| Prioritise | Divides the route into 100 m sections, groups tracks and checks nearby pothole boxes for overlap. It retains the original observations. | [Scoring and grouping](src/inspections/domain.py) |
| Review | Shows segment condition, coverage, photos, score contributions and exportable rankings in Streamlit and Folium. | [Dashboard](src/inspections/dashboard.py) |

Each distinct defect starts with its [class weight](configs/class_weights.json) multiplied by peak confidence. Repeated frames, missing evidence and uncertain coverage adjust the score. The [inspection policy](configs/inspection_policy.json) sets the thresholds. Segments with scored defects are Fair below 3 points, Poor from 3 to below 8 and Critical from 8 upwards.

**A section with no detections may still contain hazards.** The app distinguishes insufficient coverage from an inspected section with no detections. Critical sections trigger an inspection warning. Numeric speed examples are provisional. Real drives require locally validated rules, a known posted limit and adequate evidence before a number appears.

## 4. Setup and run

### Try the included sample

Use Python 3.11, Git and a fresh virtual environment. The sample runs on CPU without loading model weights. OpenStreetMap tiles need internet access.

```bash
git clone https://github.com/GregTheGreatestOfAllTime/RoadLens.git
cd RoadLens
python -m venv .venv
```

Activate with `.venv\Scripts\Activate.ps1` in PowerShell or `source .venv/bin/activate` on macOS/Linux. Then run the following commands from the repository root.

```bash
python -m pip install -r requirements-app.txt
python -m examples.inspection_demo
```

1. Open the [dashboard](http://127.0.0.1:8518) or [interactive API](http://127.0.0.1:8010/docs).
2. Select the Marina drive and D40. The map should show two matching observations. Select a marker to see its evidence.
3. Open **Segments** and choose `marina-S00001`. Check both contributing defects and the critical warning. The segment assessment still includes all classes.
4. Open **Reports** and download the segment CSV. Stop both services with Ctrl+C.

### Inspect your own recording

Install Git LFS. With the same environment active, run the following commands for the default detectors and an empty inspection database.

```bash
git lfs install
git lfs pull --include="models/*.pt,models/*/*.pt"
python -m pip install -r requirements.txt
python -m uvicorn src.inspections.api:app --host 127.0.0.1 --port 8000
```

In a second terminal, activate the environment and run `python -m streamlit run app.py --server.address 127.0.0.1`. Open the [local app](http://127.0.0.1:8501), enable **Inspection dashboard** and choose **Inspect drive**. Add a short video and continuous GPX track. Enter the video start time relative to the first GPS fix in seconds. Leave P2 off for the standard run.

See the [upload guide](docs/inspection_app.md) for storage, API fields and GPS limitations. Keep the app on localhost. It stores location and image evidence and has no multi-user authentication.

## 5. Data or components

| Resource | Purpose and availability |
|---|---|
| [Chennai sample](examples/inspection_mock.json) | Two synthetic drives, 14 sections and 20 observations. The [demo script](examples/inspection_demo.py) creates sample illustrations locally. |
| [RDD2022 India](https://github.com/sekilab/RoadDamageDetector) | Labelled road images for training and evaluation. [Split IDs and preparation instructions](data/README.md) are included. Download original data separately. |
| [ThirdEye Labs Indian road dataset](https://huggingface.co/datasets/thirdeyelabs/indian-road-dataset) | Indian drive sequences with GPS for [route and synchronisation checks](docs/video_gps.md). |
| [Weights](models/), [training notebook](notebooks/), [configuration](configs/) | Default checkpoints are tracked through Git LFS. The [optional P2 profile](docs/stage10_p2_integration.md) requires its separate verified checkpoint. |

The six labels are D00 wheel-mark crack, D01 construction-joint crack, D10 transverse crack, D20 alligator crack, D40 pothole and D44 white-line deterioration. No custom hardware is required.

## 6. Results

The [held-out comparison](results/benchmarks/fusion/test_metrics.json) used 371 images with 792 labelled objects. The default fusion run excluded P2.

| Detector | Precision | Recall | mAP50 | mAP50–95 |
|---|---:|---:|---:|---:|
| YOLO11s primary | 55.74% | 50.88% | 41.50% | 17.69% |
| Combined detectors | 46.88% | 69.19% | 42.36% | 19.79% |

Fusion recovered more defects while producing more false alarms. Pothole false positives rose from 124 to 330. Inspectors should review the evidence before assigning work.

- **Poor visibility.** On 373 Indian validation images, baseline mAP50 fell from 42.5% to 3.4% in simulated fog and 2.6% in simulated rain. [Weather results](results/weather/summary.csv)
- **GPS integration.** A short Faridabad check matched 12 of 12 sampled frames to a reconstructed GPX timeline and saved 30 observations across two sections. This tested the data flow. It did not measure field accuracy. [Integration report](docs/final_integration.md)
- **Application checks.** Fifty targeted tests passed across the application, GPS and detector adapters. Repeated sightings can still be split or nearby potholes grouped incorrectly. The priority score has no calibration against crash risk.

Run the two application test suites after installing the app dependencies.

```bash
python -m unittest discover -s tests -p test_inspections.py
python -m unittest discover -s tests -p test_condition.py
```

## 7. Demo and pitch links

- [Run the interactive dashboard demo](#4-setup-and-run) with the [included sample](examples/inspection_mock.json).
- The video and pitch deck are not published in this repository.

## 8. Team

The following contributions are attributed using the [repository history](https://github.com/GregTheGreatestOfAllTime/RoadLens/commits/main/).

| Contributor | Work |
|---|---|
| Rithul | Video and GPS integration, inspection API, dashboard, mapping, reporting and application tests |
| arpanshettihalli | YOLO11s baseline, detector integration, pothole specialist, training and model evaluation |
