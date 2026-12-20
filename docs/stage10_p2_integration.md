# Stage 10: Optional P2 Pothole Candidate

## Integration summary

The Stage 9 P2 checkpoint is registered as a separate optional RoadLens
detector named `p2_pothole`. Its single source class, `0: pothole`, maps to
canonical RoadLens class `D40`. The adapter returns the standard `Detection`
format and records `p2_pothole` as its provenance.

The default configuration keeps `use_p2_pothole_detector` disabled and does
not add P2 to the default fusion model list. Existing YOLO11, RDD, YOLOv8m
pothole, segmentation, and legacy entry points retain their configuration and
behavior. P2's initial candidate confidence threshold is `0.25`; it has not
been tuned using locked-evaluation results.

## Checkpoint identity and availability

Configured checkpoint:

`results/benchmarks/stage8-d40/training_outputs/checkpoint_binaries/P2_verified_yolov8s_specialist/weights/best.pt`

Required SHA-256:

`24433e5d2233411862c775e99ea095ac13525eeb15bc9f7442c7cad5f929f442`

`P2PotholeYOLOAdapter` computes the file hash and checks it against this
expected value before constructing the Ultralytics model. A mismatch raises a
`ValueError` before model loading. A missing file raises a clear
`FileNotFoundError`. When the optional candidate is selected by fusion, the
existing fusion builder reports a missing checkpoint with a warning and
continues without P2.

The checkpoint itself is an external artifact and is not included in Git.
Provision it at the configured path and verify its SHA-256 in each deployment
environment. No model weights or datasets were added to Git, and Stage 5/6
results were not modified.

## Configuration and use

The standard `configs/detectors.json` has P2 disabled. The candidate profile
`configs/detectors.stage9-p2.json` enables `p2_pothole` as an additional fusion
source while retaining the existing pothole detector. To construct the
candidate explicitly:

```python
from pathlib import Path

from src.detectors import build_fused_detector, load_pipeline_config

config = load_pipeline_config(Path("configs/detectors.stage9-p2.json"))
detector = build_fused_detector(config)
```

The P2 specialist and fusion confidence thresholds in the candidate profile
are both `0.25`; the existing detectors' thresholds and fusion IoU remain
unchanged. The default profile and legacy inference entry points do not select
P2.

## Stage 9 results and limitations

Stage 9 evaluated 348 locked images once. Fixed-threshold metrics were
recovered from saved predictions without rerunning inference. At confidence
`0.25` and matching IoU `0.50`, the reported results were:

Native Ultralytics precision/recall are curve-derived at its internal operating
point (`46.6% / 33.3%`). They are distinct from the fixed-threshold values
below.

| Metric | Result |
| --- | ---: |
| Precision | 66.67% |
| Recall | 20.51% |
| F1 | 31.37% |
| mAP50 | 36.5% |
| mAP50-95 | 16.3% |

These results indicate low recall: the fixed-threshold evaluation missed many
ground-truth potholes. The candidate should not be treated as a standalone
replacement for the existing detector, and these locked-set metrics do not
establish generalization to other roads, cameras, or conditions. Keep P2
optional, review its detections in context, and choose any future operating
threshold using a separate validation set rather than the locked evaluation.
No retraining or locked-set threshold tuning was performed.

## CPU smoke test

The hash-verified P2 adapter was run on CPU with image size 640 and confidence
`0.25` using three non-locked sample images:

| Sample image | Detections |
| --- | ---: |
| `sample_images/India_000004.jpg` | 0 |
| `sample_images/India_000006.jpg` | 0 |
| `sample_images/India_000008.jpg` | 0 |

All three calls completed and returned the expected list-of-`Detection`
interface. The zero detections are recorded as smoke-test outcomes only; they
are not an additional performance evaluation. These smoke tests used only
non-locked sample images; no locked-evaluation images were accessed and Stage 9
inference was not rerun.
