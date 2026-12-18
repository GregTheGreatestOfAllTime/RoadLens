# Dataset

This project uses the India subset of RDD2022 (Road Damage Detection 2022).

- Official repository: https://github.com/sekilab/RoadDamageDetector
- Dataset download: https://figshare.com/articles/dataset/RDD2022_-_The_multi-national_Road_Damage_Dataset_released_through_CRDDC_2022/21431547
- Paper: https://arxiv.org/abs/2209.08538

Download the dataset from its original source. Do not assume this repository grants rights to redistribute the original images or annotations. Check the current dataset license and follow its attribution/share-alike requirements.

## Expected local layout

The preprocessing notebook expects the India subset to contain:

```text
India/
  train/
    images/
    annotations/
      xmls/
  test/
    images/
```

The project used six labels:

| Label | Meaning |
|---|---|
| D00 | Longitudinal wheel-mark crack |
| D01 | Longitudinal construction-joint crack |
| D10 | Transverse crack |
| D20 | Alligator crack |
| D40 | Pothole |
| D44 | White-line deterioration |

The files in `splits/` are placeholders. Recover the original IDs from the experiment records or [select a new evaluation subset](../docs/validation.md). The counts below cannot reconstruct the original partitions.

Recorded split sizes: 2,920 training, 373 validation and 371 test images (3,664 total).
