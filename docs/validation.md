# Phase 5: labelled image validation

Download [RDD2022 India](../data/README.md) separately. Use `India/train` for its paired `images/<id>.jpg` and `annotations/xmls/<id>.xml` files. Install `requirements.txt` in the Python 3.11 environment and supply a local six-class YOLO detector checkpoint.

## Choose IDs before inference

`data/splits/val.txt` is a placeholder. If you have the original saved validation dataframe, export its stem column with `val_df['image_id'].to_csv('local-val.txt', index=False, header=False)`. Verify membership against the saved experiment records. Counts alone cannot recover the split.

Otherwise, create a **new local subset**. For example, run this from the repository root after setting the path:

```python
from pathlib import Path
import random

train = Path('D:/RDD2022/India/train')
pool = sorted(p.stem for p in (train / 'annotations/xmls').glob('India_*.xml')
              if (train / 'images' / f'{p.stem}.jpg').is_file())
ids = random.Random(42).sample(pool, 50)
Path('local-val.txt').write_text('\n'.join(ids) + '\n', encoding='utf-8')
```

Keep the list and sampling method with the report. Use one unique `India_` plus digits stem per line, without comments or extensions. Training overlap is unknown unless checked against training records. A new sample may include training images; do not report it as historical validation or held-out test performance.

## Run and interpret

```powershell
.\.venv\Scripts\python.exe src/evaluation.py --train D:/RDD2022/India/train --ids local-val.txt --model models/best.pt --conf 0.25 --iou 0.5 --weather --seed 42 --output results/validation.json
```

The JSON records IDs, sample size and thresholds. For each image, predictions in descending confidence order match the highest-IoU unused box of the same class if IoU meets the threshold. Coordinates are continuous pixel `xyxy`. Other labels are ignored; images without selected objects still count. Per class, precision = TP/(TP+FP), recall = TP/(TP+FN); `null` means a zero denominator.

Omit `--weather` for originals only. Albumentations 2 applies darkness, fog and rain separately to the same ordered images without moving boxes. Each synthetic `delta` is that condition minus original, in proportion units. These simulations do not establish real-weather performance.

`examples` saves the first false positive and missed annotation per class when present, with image ID and box. Inspect the corresponding pixels and XML for ambiguous labels, duplicate detections and localization errors. Route double counting, GPS drift, missed hazards and segment rankings require separate manual review.
