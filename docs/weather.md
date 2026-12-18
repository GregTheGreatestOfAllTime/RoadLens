# Visibility evaluation on Indian road images

RoadLens evaluates the unchanged YOLO11s checkpoint on 373 Indian validation images with 779 labelled boxes. Each original image has three simulated variants. The four runs contain 1,492 image evaluations but only 373 independent image IDs.

![Validation metrics on original and simulated images](../results/weather/comparison.png)

[Overall results](../results/weather/summary.csv) · [Results by class](../results/weather/by_class.csv) · [Input checksums](../results/weather/inputs.json)

## Findings

| Condition | Precision | Recall | mAP50 | Change in points |
| --- | ---: | ---: | ---: | ---: |
| Original | 50.19% | 40.31% | 42.50% | — |
| Simulated darkness | 45.39% | 36.02% | 36.28% | −6.22 |
| Simulated fog | 25.96% | 6.86% | 3.40% | −39.11 |
| Simulated rain | 48.03% | 4.41% | 2.61% | −39.90 |

**Rain produced the lowest mAP50 at these settings.** Its 48.03% precision masks a recall of only 4.41%. A low damage score in poor visibility should trigger manual review before anyone deprioritises a segment.

Potholes (D40, 303 boxes) fell from 51.52% AP50 to 44.31% in darkness, 5.16% in fog and 2.11% in rain. Alligator cracks (D20, 203 boxes) fell from 62.03% to 50.78%, 7.94% and 7.48% respectively. White-line deterioration (D44) held up better in darkness at 58.15% versus 57.44% originally. That small increase does not establish an improvement in real night footage.

For a concrete demo, select D40 in the dashboard examples. On India_000067 the model returned four boxes in the original, two in darkness and zero in fog and rain at 0.25 confidence. These counts include all predicted classes.

## How to read the results

- AP50 measures detection quality for a class across confidence thresholds. A box must reach at least 0.50 intersection over union with a matching label. mAP50 averages over six classes. mAP50–95 also averages over ten overlap thresholds from 0.50 to 0.95.
- Changes in the CSVs are signed percentage points from the original condition. For example, a drop from 42% to 36% is −6 points.
- Validation uses the notebook's Ultralytics defaults, with a 0.001 confidence floor and NMS IoU of 0.7. Precision and recall use the confidence that maximises the smoothed mean F1 curve in **each** run. Compare AP to assess changes across thresholds. The dashboard's example detections and ordinary drive audits use 0.25 confidence.
- D10 has only six boxes. D01 has ten. A few errors can shift their AP substantially. See the per-class CSV before interpreting the overall change.

## Inputs and protocol

The notebook downloaded [musfequa/india-road-damage](https://www.kaggle.com/datasets/musfequa/india-road-damage), an Indian subset of [RDD2022](https://doi.org/10.6084/m9.figshare.21431547.v1). Follow the dataset's attribution and licence requirements. Raw and transformed images, annotations and example sheets remain local.

The checked-in split files originally contained placeholders. The reconstruction filters out empty annotations and labels outside the six project classes. It uses the five duplicate pairs printed in the notebook, groups the images, then applies the same two multilabel stratified shuffle splits with seed 42. This recovers 2,920 training, 373 validation and 371 test IDs. All 371 test IDs match the existing score table. The validation class supports and all six original AP50 results match. The original dataframes were unavailable. Duplicate checks in the notebook used a limited filename window, so related frames could still occur across splits.

The script evaluates the validation split only. It keeps original JPEGs unchanged and writes lossless PNGs for the transformed images. Each condition starts from the same original. The numeric suffix of each image ID seeds its transform. All bounding boxes remain unchanged.

| Condition | Albumentations 2.0.8 transform |
| --- | --- |
| Normal | No change |
| Darkness | RandomGamma, gamma 2.0 |
| Fog | RandomFog, coefficient 0.50 and alpha 0.08 |
| Rain | RandomRain, default rain type, blur 3 and brightness multiplier 0.8 |

These are single settings per condition. RandomFog applies Gaussian blur after adding haze. For a 720 × 720 image the kernel is 25 × 25 pixels, which can obscure fine cracks. Rain also changes brightness and blur. These tests cannot isolate the effect of haze alone or establish performance in real rain, fog or darkness. The study does not measure crash risk, repairs needed, GPS accuracy or unique defects.

## Reproduce the evaluation

For viewing the committed metrics, use **Weather evaluation** in the Streamlit sidebar. No dataset download is required for the tables or chart.

For a new run, use Python 3.11 and a dedicated environment with the project requirements and Git LFS checkpoint. Save the unmodified Kaggle archive as `data/raw/india-road-damage.zip`. The ZIP should contain `India/train/images/` and `India/train/annotations/xmls/`. Run from the project root.

```bash
python -m pip install -r requirements.txt -r requirements-weather.txt
git lfs pull
python -m src.weather all
python -m unittest discover -s tests -v
```

The saved IDs are sufficient for evaluation. Optionally rerun `python -m src.weather split` to regenerate all three lists from the source archive. It checks the split sizes, class supports and test IDs before writing.

To resume, replace `all` with a single stage (`normal`, `darkness`, `fog` or `rain`), then run `python -m src.weather report` after all four have completed. Use the same archive, model and software for all four. The report checks that the labels match and the normal run is within 0.1 percentage point of the baseline. It writes aggregate results under `results/weather/` and local side-by-side comparisons under `data/processed/weather/examples/`. Each sheet uses the first validation ID containing the selected class. Other classes can occur in the same image.

Reference run on CPU with Ultralytics 8.4.246, PyTorch 2.12.0, image size 640, batch 8, NumPy 2.4.4, OpenCV 5.1.0 and iterative-stratification 0.1.9.
