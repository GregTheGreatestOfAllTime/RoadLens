# Stage 9 Locked Evaluation — Final Recovery Record

## Evaluation summary

Inference was performed only once on all 348 locked images. The original runner
failed only during PR-curve filename post-processing: it expected
`PR_curve.png`, while Ultralytics generated `BoxPR_curve.svg`. Fixed-threshold
metrics were recovered from the saved predictions without rerunning inference.

| Measure | Result |
| --- | ---: |
| Locked images | 348 |
| Ground-truth potholes | 156 |
| True positives (TP) | 32 |
| False positives (FP) | 16 |
| False negatives (FN) | 124 |
| Native Ultralytics precision (curve-derived) | 46.6% |
| Native Ultralytics recall (curve-derived) | 33.3% |
| Fixed-threshold precision (confidence 0.25) | 0.666667 (66.67%) |
| Fixed-threshold recall (confidence 0.25) | 0.205128 (20.51%) |
| Fixed-threshold F1 (confidence 0.25) | 0.313725 (31.37%) |
| mAP50 | 0.365 (36.5%) |
| mAP50-95 | 0.163 (16.3%) |
| Selected P2 checkpoint SHA-256 | `24433e5d2233411862c775e99ea095ac13525eeb15bc9f7442c7cad5f929f442` |

Fixed-threshold precision, recall, and F1 use confidence `0.25` and matching
IoU `0.50`. The TP/FP/FN values are their operating-point counts.

## Curve-derived versus fixed-threshold metrics

Native Ultralytics precision/recall are **46.6% / 33.3%**, curve-derived at its
internal curve-selected operating point. They are distinct from fixed-threshold
precision/recall of **66.67% / 20.51%** at confidence `0.25` and matching IoU
`0.50`; do not conflate or substitute one pair for the other. The fixed-
threshold TP/FP/FN counts are `32/16/124`.

## Methodology and model integrity

- No threshold tuning or retraining was performed.
- The Stage 9 evaluation used FP32 inference at image size 640. Its AP
  confidence floor was `0.001`.
- The checkpoint hash recorded above identifies the selected P2 model.
- The original annotations, selected checkpoint, and frozen evaluation
  settings were preserved; no Stage 5/6 results were modified.
- No checkpoint, source annotation, or locked image is included in this report.

## Drive artifact preservation

The Colab metadata listing supplied for
`Google Drive/RoadLens/Stage9_recovery/final_outputs/` reports 363 total files
and lists the following seven plot assets:

| Drive path | Bytes |
| --- | ---: |
| `confusion_matrix_conf0.25.png` | 28,070 |
| `locked_eval/BoxF1_curve.svg` | 6,771 |
| `locked_eval/BoxPR_curve.svg` | 6,746 |
| `locked_eval/BoxP_curve.svg` | 6,352 |
| `locked_eval/BoxR_curve.svg` | 5,771 |
| `locked_eval/confusion_matrix.svg` | 11,272 |
| `locked_eval/confusion_matrix_normalized.svg` | 11,269 |

All generated Ultralytics SVG plots are preserved in Drive; the six SVG files
listed above are the curves and confusion-matrix plots.

The listing also names six Ultralytics batch-preview images:
`val_batch0_labels.jpg`, `val_batch0_pred.jpg`, `val_batch1_labels.jpg`,
`val_batch1_pred.jpg`, `val_batch2_labels.jpg`, and `val_batch2_pred.jpg`.
It reports that `evaluation_metrics.json`, `operating_point_metrics.json`, and
`stage9_final_report.md` exist in Drive.

All 12 separately selected qualitative visualizations were successfully
backed up to
`Google Drive/RoadLens/Stage9_recovery/final_outputs/qualitative_visualizations/`.
They were confirmed present using a metadata-only Colab listing. Their image
contents were not inspected during this verification.

| File | Bytes |
| --- | ---: |
| `vlcsnap-00001_stage9.jpg` | 92,592 |
| `vlcsnap-00033_stage9.jpg` | 80,763 |
| `vlcsnap-00065_stage9.jpg` | 110,536 |
| `vlcsnap-00097_stage9.jpg` | 105,692 |
| `vlcsnap-00128_stage9.jpg` | 102,439 |
| `vlcsnap-00160_stage9.jpg` | 102,196 |
| `vlcsnap-00192_stage9.jpg` | 110,666 |
| `vlcsnap_2025-03-16-15h14m47s822_stage9.jpg` | 85,681 |
| `vlcsnap_2025-03-16-15h18m28s053_stage9.jpg` | 69,119 |
| `vlcsnap_2025-03-16-15h22m31s634_stage9.jpg` | 116,634 |
| `vlcsnap_2025-03-16-15h26m01s816_stage9.jpg` | 85,481 |
| `vlcsnap_2025-03-16-15h31m42s236_stage9.jpg` | 82,019 |

**Preservation status:** the supplied Colab metadata verifies all seven listed
plots and all 12 separately selected qualitative visualizations in the Drive
folder. Drive itself was not directly accessible from this workspace, so this
verification relies on the supplied file inventory; no image contents were
opened.

## RoadLens inference-pipeline integration

The existing specialist pothole adapter supports a one-class `pothole` model
mapped to canonical RoadLens class `D40`. The local P2 checkpoint is available
at:

`results/benchmarks/stage8-d40/training_outputs/checkpoint_binaries/P2_verified_yolov8s_specialist/weights/best.pt`

A candidate-only profile is provided at
[`configs/detectors.stage9-p2.json`](../../../configs/detectors.stage9-p2.json).
Stage 10 registers P2 as a separate optional `p2_pothole` detector. The default
[`configs/detectors.json`](../../../configs/detectors.json) keeps P2 disabled
and leaves its existing fusion model list unchanged. The candidate profile
retains the existing pothole detector and adds P2 to fusion at confidence
`0.25`; its fusion IoU remains `0.4`. Load the candidate explicitly by passing
its path to `load_pipeline_config(config_path)` before constructing the
registry/fused detector.

The P2 weights are not added to Git. A deployment checkout must provision the
checkpoint at the configured path and verify its SHA-256 before activation.
