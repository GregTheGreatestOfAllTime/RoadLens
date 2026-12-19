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

The split files in `splits/` list image IDs without file extensions. They preserve the existing experiment's assignments; they do not include image data or annotations.

Recorded split sizes: 2,920 training, 373 validation and 371 test images (3,664 total).

The ID lists were reconstructed using the notebook's five recorded duplicate pairs and its two seeded group splits. All 371 test IDs match the saved image scores, and the rerun reproduces all six validation AP50 values. See [reproduction details](../docs/weather.md). The original training dataframes were unavailable.

## Stage 5 local evaluation copy

The evaluator accepts only the recorded archive SHA-256 and verifies the saved split-list hashes in [`splits/evaluation_manifest.json`](splits/evaluation_manifest.json). This small metadata file contains no images or labels; it makes the expected archive and frozen partitions verifiable without relying on the machine-local reconciliation report.

The Stage 5 benchmark uses version 1 of the [India Road Damage Kaggle dataset](https://www.kaggle.com/datasets/musfequa/india-road-damage), maintained by MUSFEQUA. This is an alternative mirror, not the original RDD2022 publisher. Kaggle's dataset metadata reports its license as **Unknown**; do not treat the mirror as a new license grant or redistribute its archive. The original source is RDD2022/CRDDC 2022, cited through the [official repository](https://github.com/sekilab/RoadDamageDetector) and [Figshare record](https://doi.org/10.6084/m9.figshare.21431547.v1). The archive is stored outside this repository at `/home/arpan-izuvan/roadlens-datasets/india-road-damage.zip`; it is not included in Git.

The saved split IDs are used unchanged. The mirror contains 7,706 India training image/XML pairs; all 3,664 IDs in the saved train, validation and test manifests are present, with no duplicate IDs or cross-split overlap. The other 4,042 pairs are not assigned to a saved split and are retained in the external archive, not silently added to a partition. The exact reconciliation, including unmatched IDs, is recorded outside the repository at `/home/arpan-izuvan/roadlens-datasets/split-reconciliation.json`.
