# RoadLens: inspect a dashcam route

Upload a short drive and GPS track to review approximately 100 m segments. Select a segment to find it on the map, inspect the strongest sighting of each track and download the results. The initial route uses scripted detections and synthetic images.

## Run locally (Windows PowerShell)

From the directory containing `app.py`, with Python 3.11 and Git LFS installed:

```powershell
git lfs pull
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m streamlit run app.py
```

The synthetic example opens without weights. Uploads require the trusted LFS checkpoint. OpenStreetMap tiles require internet access and disclose the viewed area to the tile service. Use local, cleared footage.

Choose **Video** or **Image sequence** (names in seconds, e.g. `0.jpg`, `0.5.jpg`, `1.jpg`). Supply GPX with timed track points or a UTF-8 CSV like this:

```csv
timestamp,lat,lon
0,12.98000,80.23000
1,12.98009,80.23000
2,12.98018,80.23000
```

CSV seconds use the video clock; GPX starts at its first point. Add a positive offset if the GPS recording started after the video. Verify alignment at a landmark. Select **Inspect route**. A short sample may have only incomplete segments. See [optional YOLOP setup](models/README.md).

```mermaid
flowchart LR
    Frames --> YOLO11s --> ByteTrack --> Evidence
    Frames --> YOLOP --> Segments
    GPS --> Segments
    Evidence --> Segments --> Rankings --> Dashboard
```

Run ` .\.venv\Scripts\python.exe -B -m unittest discover -s tests -v` from the same directory. Tested on Windows with Python 3.11, CPU Torch 2.16.0, Ultralytics 8.4.247, OpenCV 5.1.0, pandas 3.1.2, Streamlit 1.68.0, streamlit-folium 0.28.1, Folium 1.0.0, lap 0.5.14 and Albumentations 2.0.8.

## What this repository contains

- `app.py`, `src/pipeline.py`, `src/route.py`: review interface, video tracking and route analysis.
- `models/best.pt`: trained YOLO11s checkpoint via Git LFS.
- `src/predict.py`: run detection and calculate image-level scores.
- `src/scoring.py`: reusable confidence-weighted scoring function.
- `configs/class_weights.json`: configurable class severity weights.
- `data/`: dataset instructions and split placeholders.
- `results/`: evaluation metrics and generated score tables.
- `notebooks/`: training and evaluation notebook.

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

## Standalone image scoring

With the environment activated, run:

```bash
python src/predict.py --model models/best.pt --source path/to/images --output results/image_damage_scores.csv
```

The source can be one image or a directory containing images. Inference runs one image at a time to reduce GPU memory usage. Add `--device cpu` to run on CPU.

## Reproducibility

The original partitions are missing. The summary records 371 test images scored, but `results/test_scores.csv` contains six example rows. See [validation instructions](docs/validation.md) and [submission materials](docs/submission.md).

The duplicate-check procedure was based on perceptual similarity checks within a limited filename window; it should not be described as complete capture-sequence leakage prevention.

## Limitations and future work

- Detection performance is uneven across classes; D10 had particularly weak validation performance.
- Image-level scores depend on model predictions and the chosen class weights.
- Current scores do not account for physical damage area, road length, traffic exposure or environmental context.
- RDD2022 annotations do not provide GPS coordinates or capture-sequence metadata in the XML files used here.
- GPS locates the camera. ByteTrack can split, merge or miss defects; inspect the images before dispatching a crew. Real route accuracy remains unverified.
- Synthetic weather experiments are proxies for adverse weather. See [remaining checks](IMPLEMENTATION_PLAN.md).

## License and attribution

Add the project's chosen software license in `LICENSE` after reviewing the obligations of the Ultralytics YOLO framework and any code or assets included. The dataset has its own separate license and attribution requirements; see the original dataset source. Do not imply that this repository relicenses RDD2022 images.
