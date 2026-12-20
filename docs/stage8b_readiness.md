# Stage 8B Dataset Readiness

Run the final readiness audit from the repository root:

```bash
.venv/bin/python examples/stage8b_readiness.py
```

The audit reads the completed Stage 8A decision log, Stage 7 split manifest,
train/validation source YOLO labels, corrected train/validation annotations,
and specialist checkpoint. It does not open locked-evaluation images or label
files and does not start training.

Outputs are written under `results/benchmarks/stage8-d40/`. The report,
per-image annotation differences, final manifests, excluded-image reasons,
class distribution, and visualizations document the exact inputs used. A
one-class derived dataset is under ignored `data/processed/stage8-d40-ready/`.
Its `data.yaml` is written only if the readiness gate passes; when any
annotation issue blocks training, the YAML is absent.

The audit excludes all ambiguous/ignore images without changing their original
Stage 7 split. It also checks manual boxes for exact duplicates and nested
overlaps. An overlapping manual box is not merged or silently removed: its
image is excluded and training remains blocked until a reviewer confirms the
annotations represent separate objects or corrects the review log.

The local checkpoint is named and documented as YOLOv8m, but its embedded
architecture is compared against a reconstructed one-class YOLOv8s model. A
matching parameter count alone is not treated as sufficient; the effective
model YAML is compared exactly and saved with its hash.
