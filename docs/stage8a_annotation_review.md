# Stage 8A Annotation Review

The local review interface displays Stage 8 specialist candidates in descending
confidence order. It reads candidate images and the matching per-image YOLO
ground-truth labels from the local Zenodo dataset, then overlays those boxes and
the specialist predictions. The reviewer reads only train/validation label
files; it does not load the all-split COCO annotation file or touch the locked
partition. No original annotation file is modified.

## Review

From the repository root, start:

```bash
.venv/bin/python examples/stage8a_annotation_review.py serve
```

Open the localhost URL printed by the command (default port `8765`). Enter a
reviewer name or initials, navigate all candidates, choose one of:

- `confirmed existing annotation`
- `missing ground-truth annotation`
- `false positive`
- `ambiguous / ignore`

For a missing annotation, choose that decision and draw the corrected box or
boxes on the image before saving. Predictions are never converted into labels
automatically. Each save appends an audit row to
`results/benchmarks/stage8-d40/annotation_review/review_decisions.csv`; editing
a prior decision appends a new row and retains the earlier review history.

The server binds only to localhost. It validates every candidate against the
Stage 7 train/validation manifest and rejects locked-evaluation IDs at candidate
loading, image serving, and decision submission.

## Finalize reviewed annotations

After all 581 candidates have a saved decision, stop the server and run:

```bash
.venv/bin/python examples/stage8a_annotation_review.py finalize
```

Finalization refuses to proceed if any candidate is unreviewed. It emits:

- `annotation_review_summary.json`
- `corrected_train_annotations/`
- `corrected_validation_annotations/`
- `unresolved_candidates.csv` (ambiguous/ignore decisions)
- `updated_class_distribution.csv`

Corrected COCO and YOLO annotation files are derived outputs. Original source
annotations and split assignments remain unchanged. The Zenodo candidate
collection uses per-image YOLO labels (not VOC XML); any original XML files in
other dataset collections are not read or modified. Finalization does not start
training.
