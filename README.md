# Road Hazard Audit from Dashcam Video

AI-based road damage detection and image-level damage scoring using YOLO11s and the India subset of RDD2022.

**Inspection dashboard** — Start the [mock app and REST API](docs/inspection_app.md) from the repository root. No model weights or training data are needed for this demo.

```bash
python -m pip install -r requirements-app.txt
python -m examples.inspection_demo
```

Open [the dashboard](http://127.0.0.1:8518) or [the interactive API contract](http://127.0.0.1:8010/docs).

For video and GPX uploads, install the full requirements and model files. See the [inspection workflow](docs/inspection_app.md#inspect-a-recording) and [integration review](docs/final_integration.md).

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

## Detector architecture (Stages 1–5)

`src/detectors/` provides a canonical detection type, a detector interface, YOLO11s, RDD2022 YOLOv8s, specialist pothole detection and instance-segmentation adapters, a name-based model registry, and class-aware box fusion. Fusion matches same-class boxes by IoU, keeps each source confidence separately, and uses the primary model's confidence when it participates; it does not compare confidence scores across models. `FusedDetector.predict_with_individuals()` exposes each model's independent predictions alongside the fused output. Fusion has independent per-model confidence thresholds, so validation tuning does not alter the standalone adapters' defaults. Validation selected `primary`, `rdd` and `pothole`, IoU 0.40, and confidence thresholds 0.20, 0.10 and 0.28 respectively. The original YOLO11 image/video entry points remain available as a fallback.

On the 373-image validation split (779 labeled objects), primary-only scored mAP50 0.4241 and mAP50-95 0.1756. The validation-selected fused system scored mAP50 0.4317 and mAP50-95 0.1862. Per-class support and metrics, independent model results and threshold sweeps are saved in `results/benchmarks/fusion/validation_selection.json`; per-image predictions are saved in the corresponding prediction files in that directory. These settings were selected using validation only.

The one-time evaluation on the held-out test split (371 images, 792 labeled objects) scored:

| Model | Precision | Recall | mAP50 | mAP50-95 |
|---|---:|---:|---:|---:|
| YOLO11 primary | 0.5574 | 0.5088 | 0.4150 | 0.1769 |
| RDD2022 (four shared classes) | 0.3973 | 0.3062 | 0.3216 | 0.1486 |
| Specialist pothole (D40 only) | 0.7112 | 0.7178 | 0.7720 | 0.4446 |
| Fused | 0.4688 | 0.6919 | 0.4236 | 0.1979 |

Fusion increased recall and mAP50-95 overall, but the D40 operating point has a substantial false-positive trade-off: 330 false positives and 80 false negatives, compared with primary-only's 124 false positives and 175 false negatives. RDD's standalone D40 result was 0 true positives and 147 false positives at its selected threshold. Do not interpret the aggregate gain as evidence that each source improves every class. Full per-class metrics and preserved predictions are in `results/benchmarks/fusion/test_metrics.json` and the adjacent prediction files.

The segmentation model is registered with `pothole -> D40` but remains disabled by default (`use_pothole_segmentation: false`) while its small held-out evaluation is below a production-quality bar. If enabled, its masks are attached only to matched D40 detections and do not alter detection confidence or model-agreement counts. The RDD model maps longitudinal crack, transverse crack, alligator crack, and pothole to D00, D10, D20, and D40; it does not emit D01 or D44. The specialist models map their verified `pothole` class to D40. Checkpoint sources, revisions, hashes, architecture, and licensing status are documented in the corresponding model directories.

### Stage 6: optional low-light enhancement

Retinexformer is available as an opt-in preprocessing stage for dark frames.
It preserves original-image inference as the default, supports a manual
per-frame override, and keeps windshield-glare handling separate. Checkpoint
setup, verified hashes, attribution, preprocessing details and the current
evaluation results are recorded in [`docs/retinexformer.md`](docs/retinexformer.md).
A separate MWPD nighttime set was benchmarked without reusing the consumed
Stage 5 test split, but its six-frame locked partition is too small to select a
checkpoint or claim detection improvements.

Independent predictions are saved in `results/benchmarks/rdd2022_yolov8s/sample_predictions.json` and `results/benchmarks/pothole-yolov8m/sample_predictions.json`; regenerate them with `python -m examples.benchmark_detectors` and `python -m examples.benchmark_pothole`. `python -m examples.benchmark_pothole_thresholds` reproduces the Stage 3 threshold sweep (4 detections at 0.05, 1 at 0.10, and none at 0.20 or 0.28; the configured default remains 0.28). The Stage 4 held-out mask evaluation and manually screened clean-road negatives are recorded in `results/benchmarks/pothole-yolov8s-segmentation/evaluation.json`; regenerate them with `python -m examples.benchmark_pothole_segmentation`. The six RoadLens sample images have no authoritative pothole labels, so their visual screening is not treated as ground truth. The model card's published validation mAP is not a RoadLens result.

### Stage 5 evaluation workflow

The fusion evaluator uses the saved train, validation and test manifests and the labeled archive described in [`data/README.md`](data/README.md). Run validation selection first:

```bash
python -m examples.evaluate_fusion \
  --archive /path/to/india-road-damage.zip \
  --split validation \
  --device cpu
```

Train metrics are reported but do not select settings. Per-model confidence thresholds are selected by validation micro-F1 at box IoU 0.50; model membership and the fusion IoU threshold are selected by validation mAP50-95. YOLO11, RDD2022 and the specialist pothole detector are also evaluated independently. The script saves per-image individual and fused predictions, class-level metrics, false positives/negatives, checkpoint hashes and inference latency under `results/benchmarks/fusion/`. It updates `configs/detectors.json` and writes `validation_freeze.json` only after a successful validation run. The test command verifies the archive, configuration, model checkpoints and test-manifest hashes against that freeze before opening test annotations, then writes a one-time evaluation marker:

```bash
python -m examples.evaluate_fusion \
  --archive /path/to/india-road-damage.zip \
  --split test \
  --device cpu
```

The test partition must not be used to adjust thresholds or fusion configuration. The segmentation model and Retinexformer are not part of this fusion evaluation.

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
