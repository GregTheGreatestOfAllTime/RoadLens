# Road Hazard Audit from Dashcam Video

AI-based road damage detection and image-level damage scoring using YOLO11s and the India subset of RDD2022.

**Joining the project?** Start with the [team handoff](docs/HANDOFF.md) for setup, a smoke test and open tasks. The [implementation plan](IMPLEMENTATION_PLAN.md) tracks progress by phase.

**Weather evaluation** — Open the sidebar toggle for paired results on the same 373 labelled Indian images. See [methods and limitations](docs/weather.md) and [class-level results](results/weather/by_class.csv).

> **Project status** — YOLO11s detection, image scoring and [GPS-linked video audits](docs/video_gps.md) are implemented. Segment scores are for inspection prioritisation. They have not been calibrated against crash outcomes.

## What this repository contains

- `app.py` and `src/audit.py` provide the Streamlit dashboard and one-command video audit.
- `src/video_gps.py` and `src/segment_report.py` support independent synchronisation and CSV reporting.

- `models/best.pt`: trained YOLO11s checkpoint stored with Git LFS.
- `src/predict.py`: run detection and calculate image-level scores.
- `src/scoring.py`: reusable confidence-weighted scoring function.
- `configs/class_weights.json`: configurable class severity weights.
- `data/`: dataset instructions, class mapping and split image IDs (no original images).
- `results/`: evaluation metrics and generated score tables.
- `notebooks/`: training and evaluation notebook.

## Run the dashboard

Use a Python 3.11 environment with Git LFS installed. Run from the repository root.

```bash
git lfs pull
python -m pip install -r requirements.txt
python -m streamlit run app.py --server.address 127.0.0.1
```

Upload a dashcam video and GPS CSV or ThirdEye JSON, or [prepare the five Indian drives](docs/video_gps.md#indian-road-samples).
For road masks, run `python -m examples.fetch_mask` before starting the dashboard.
See the [five-route results, model pilot and review guide](docs/reliability.md) for reproduction steps.
The dashboard separates repeated surface evidence from markings and uncertain sightings.
The [Panipat example](docs/video_gps.md#panipat-night-review) illustrates two night detections excluded from priorities.

## Dataset

This project uses the India subset of **RDD2022 (Road Damage Detection 2022)**.

- [Official RDD2022 repository](https://github.com/sekilab/RoadDamageDetector)
- [RDD2022 dataset on Figshare](https://figshare.com/articles/dataset/RDD2022_-_The_multi-national_Road_Damage_Dataset_released_through_CRDDC_2022/21431547)
- [RDD2022 paper](https://arxiv.org/abs/2209.08538)

Download the dataset separately and follow [`data/README.md`](data/README.md). The original images and annotations are not redistributed in this repository. Check the dataset's current license and attribution requirements before use or redistribution.

### Selected classes

| ID | Label | Description |
|---:|---|---|
| 0 | D00 | Longitudinal wheel-mark crack |
| 1 | D01 | Longitudinal construction-joint crack |
| 2 | D10 | Transverse crack |
| 3 | D20 | Alligator crack |
| 4 | D40 | Pothole |
| 5 | D44 | White-line deterioration |

## Baseline model

- Architecture: YOLO11s
- Input size: 640
- Number of classes: 6
- Confidence threshold used for the initial scoring run: 0.25

Validation metrics from the recorded baseline:

| Metric | Value |
|---|---:|
| Precision | 0.502 |
| Recall | 0.403 |
| mAP50 | 0.425 |
| mAP50-95 | 0.191 |

These are validation results, not test-set metrics. Add your exact test evaluation metrics separately if/when available.

## Scoring methodology

For each detected object:

`instance_score = class_weight × detection_confidence`

For an image:

`image_damage_score = sum(instance_score for every detection)`

This is an experimental, confidence-weighted image-level damage score. The weights are initial assumptions, not empirically calibrated accident-risk values. The score is not a probability of an accident or a calibrated measure of road safety.

See [`docs/scoring_methodology.md`](docs/scoring_methodology.md).

## Setup

Python 3.10+ is recommended. Install dependencies:

```bash
pip install -r requirements.txt
```

Place the trained checkpoint at `models/best.pt`, then run:

```bash
python src/predict.py --model models/best.pt --source path/to/images --output results/image_damage_scores.csv
```

The source can be one image or a directory containing images. Inference runs one image at a time to reduce GPU memory usage. Add `--device cpu` to run on CPU.

## Reproducibility

The `data/splits/` directory contains image IDs for the train, validation and test partitions. The corresponding dataset files must be downloaded separately. The split IDs alone do not contain images or annotations.

The duplicate-check procedure was based on perceptual similarity checks within a limited filename window; it should not be described as complete capture-sequence leakage prevention.

## Limitations and future work

- Detection performance is uneven across classes; D10 had particularly weak validation performance.
- Image-level scores depend on model predictions and the chosen class weights.
- Current scores do not account for physical damage area, road length, traffic exposure or environmental context.
- RDD2022 annotations do not provide GPS coordinates or capture-sequence metadata in the XML files used here.
- Repeated views of one defect can influence multiple frame scores. Detection totals count observations, not unique defects.
- The [weather comparison](docs/weather.md) uses simulated conditions. Performance on real night, rain and fog recordings remains unverified.

## License and attribution

Add the project's chosen software license in `LICENSE` after reviewing the obligations of the Ultralytics YOLO framework and any code or assets included. The dataset has its own separate license and attribution requirements; see the original dataset source. Do not imply that this repository relicenses RDD2022 images.
