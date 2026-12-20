# Stage 8 D40 Colab Training Guide

The notebook prepares two separate one-class experiments on a Colab T4:

- **P1:** COCO-pretrained YOLO11s from the pinned Ultralytics `v8.4.0` asset.
- **P2:** the verified one-class YOLOv8s pothole specialist (`11,135,987`
  parameters). The checkpoint is named under a `yolov8m` folder, but its
  embedded architecture and parameter count match YOLOv8s, not YOLOv8m.

The notebook does not start training unless its explicit
`AUTHORIZE_TRAINING` flag is deliberately changed from `False` to `True`.
It also requires the operator to set
`MANUAL_BOX_VISUAL_REVIEW_CONFIRMED = True` after reviewing the three current
manual-box visualizations, as requested by the Stage 8B readiness report.
It does not read or evaluate the locked-evaluation images, change annotations,
or modify Stage 5/6 results.

## 1. Stage the approved files in Google Drive

Create `MyDrive/RoadLens/Stage8/` and preserve the repository-relative layout.
From the RoadLens repository root, copy only the ready train/validation dataset,
the listed Stage 8B artifacts, the architecture YAML, and the specialist
checkpoint. `rsync -L` dereferences the local ready-dataset symlinks so the
Drive images are real files:

```bash
DEST="/path/to/GoogleDrive/MyDrive/RoadLens/Stage8"

mkdir -p "$DEST/data/processed" \
  "$DEST/results/benchmarks/stage8-d40" \
  "$DEST/results/benchmarks/stage8-d40/corrected_annotation_visualizations" \
  "$DEST/models/pothole-yolov8m"

rsync -aL --exclude='data.yaml' data/processed/stage8-d40-ready/ \
  "$DEST/data/processed/stage8-d40-ready/"

cp -p results/benchmarks/stage8-d40/final_train_manifest.csv \
  results/benchmarks/stage8-d40/final_validation_manifest.csv \
  results/benchmarks/stage8-d40/excluded_for_training.csv \
  results/benchmarks/stage8-d40/training_ready_report.json \
  results/benchmarks/stage8-d40/specialist_training_architecture.yaml \
  "$DEST/results/benchmarks/stage8-d40/"

cp -p models/pothole-yolov8m/best.pt \
  "$DEST/models/pothole-yolov8m/best.pt"

cp -p \
  results/benchmarks/stage8-d40/corrected_annotation_visualizations/vlcsnap-2025-02-18-17h02m58s718_manual_boxes.jpg \
  results/benchmarks/stage8-d40/corrected_annotation_visualizations/vlcsnap-2025-02-19-14h19m20s868_manual_boxes.jpg \
  results/benchmarks/stage8-d40/corrected_annotation_visualizations/vlcsnap-2025-02-26-20h38m02s518_manual_boxes.jpg \
  "$DEST/results/benchmarks/stage8-d40/corrected_annotation_visualizations/"
```

The `stage8-d40-ready` tree contains only the approved 1,393 training and 255
validation images and their derived labels. Do not copy the raw external
dataset, Stage 7 locked-evaluation files, or unrelated review assets to Drive.
The notebook independently checks every manifest-listed file and label before
staging anything to the Colab VM.

Pinned input hashes:

- P1 YOLO11s (`ultralytics/assets` release `v8.4.0`):
  `85a76fe86dd8afe384648546b56a7a78580c7cb7b404fc595f97969322d502d5`
- P2 specialist checkpoint:
  `8542745fa3e4f7ee0d03d8320443c6161747ba4658d2bbd770ee93abf7a7701a`
- Verified P2 architecture YAML:
  `e7cfc9b228edfe2baf17e2d12d23de27590de6d003b801225c8d61f20711df1c`

The specialist checkpoint's source metadata declares MIT, but its repository
does not include a full license file; confirm terms with the publisher before
redistribution. Keep it in private Drive storage and do not upload it or raw
dataset files to GitHub.

## 2. Run the notebook in Colab

Open `notebooks/stage8_d40_colab_training.ipynb` in Colab, choose a **T4 GPU**
runtime, and run the cells in order. The notebook:

1. Installs only `ultralytics==8.4.246` with `--no-deps`; it records and asserts
   that the existing Torch and TorchVision versions did not change.
2. Checks the readiness report, 1,393/255 usable manifests, 1,405/256/348
   original partition counts, all 13 ambiguous exclusions, one-class labels,
   source-group separation, image decoding, and label bounds.
3. Copies only manifest-listed train/validation files to `/content` and
   generates `train_images.txt`, `val_images.txt`, and `data.yaml` from those
   manifests. It does not scan the dataset directory.
4. Downloads P1 from the pinned `v8.4.0` release and verifies its SHA-256.
   It also verifies the P2 checkpoint and architecture-YAML hashes.
5. Leaves training disabled unless `AUTHORIZE_TRAINING = True` is explicitly
   set by the operator, and requires a separate manual-box review
   acknowledgement before the training cell can proceed.

Both experiments use the same settings: 30 epochs, patience 8, 640 image size,
batch 8, 2 workers, AdamW, `lr0=0.001`, `lrf=0.01`, weight decay `0.0005`,
2 warmup epochs, 5 close-mosaic epochs, seed 42, deterministic execution,
AMP, no cache, validation, and plots. They train sequentially into distinct
Drive run directories. Existing non-empty run directories are not overwritten.

## 3. Persistent outputs and boundaries

Authorized runs are saved below:

```text
MyDrive/RoadLens/Stage8/colab_runs/stage8-d40/
├── verified_input_manifest_sha256.csv
├── input_provenance/
│   ├── final_train_manifest.csv
│   ├── final_validation_manifest.csv
│   ├── excluded_for_training.csv
│   ├── training_ready_report.json
│   ├── specialist_training_architecture.yaml
│   ├── verified_data.yaml
│   ├── train_images.txt
│   └── val_images.txt
├── P1_yolo11s/
│   ├── training_config.json
│   ├── results.csv
│   ├── results.png
│   ├── weights/best.pt
│   ├── weights/last.pt
│   ├── checkpoint_hashes.json
│   └── validation_metrics.json
└── P2_verified_yolov8s_specialist/
    └── ...
```

The pinned P1 initialization weight is also retained under
`MyDrive/RoadLens/Stage8/weights/`.

Training-time validation and the explicit final validation pass use only the
manifest-listed validation set. The locked evaluation partition is not staged,
loaded, or evaluated. Training is not started by creating this notebook or by
running it with the default authorization flag.
