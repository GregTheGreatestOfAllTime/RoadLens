# Pothole instance-segmentation checkpoint

- Source repository: [keremberke/yolov8s-pothole-segmentation](https://huggingface.co/keremberke/yolov8s-pothole-segmentation)
- Pinned repository revision: `d6d5df4ac1a9e40b0180635b03198ddec88c4875`
- Checkpoint filename: `best.pt`
- Checkpoint size: 23,830,146 bytes
- Checkpoint SHA-256: `0e508c055ce9b1df031207d6fb0b952073a73812d605d8fd60035dc69ac13630`
- Model card task: instance segmentation
- Loaded Ultralytics task: `segment`
- Loaded class names: `{0: "pothole"}`
- RoadLens class mapping: `pothole -> D40`
- Configured inference: image size 640, confidence 0.25, IoU 0.45

## Architecture and compatibility

The supplied weights load with the repository's existing Ultralytics 8.4.246 installation as a `SegmentationModel`. The loaded YAML identifies `yolov8s-seg.yaml`, uses `C2f`/`Segment` blocks, and has 11,790,483 parameters, depth multiple 0.33, and width multiple 0.5. The checkpoint's LFS SHA-256 matches the downloaded file.

The model card's example recommends `ultralyticsplus==0.0.23` and `ultralytics==8.0.21`; neither was installed. No PyTorch or Ultralytics version was changed. CPU inference with `retina_masks=True` returned masks at original-image dimensions in the current environment.

## Licensing and published metrics

The model repository exposes no license field and lists no `LICENSE` file. Its licensing status is therefore unspecified; do not assume permission to redistribute or use commercially. The model card self-reports 0.92833 mAP@0.5 for boxes and masks on its validation split. Those are publisher-reported values, not results from this project.

## Evaluation data

The independent benchmark uses the pinned `manot/pothole-segmentation` test split at revision `f3f59bd298153c2079884b5cea9755f4a469d62d`. Its dataset card states CC BY 4.0; the test archive contains 80 images with dimensions from 640×640 to 1920×1080 and close-up through street-level views. Seventy-eight images have 204 pothole polygon annotations; mask-area fractions range from 0.000183 to 0.602717. The archive also contains one image with no labels that visibly contains a pothole and one image with only an `object` label; both are excluded rather than incorrectly counted as clean negatives. Three RoadLens sample roads manually screened as pothole-free supplement the evaluation as negatives; they have no authoritative masks, and their detections are reported separately from mask AP.

On CPU, 86 masks were returned on the 78 annotated-positive images, and none on the three visually screened negatives. Mean best mask IoU per ground-truth mask was 0.072707; 101-point interpolated mask AP was 0.036860 at IoU 0.50 and 0.020588 averaged over IoU 0.50:0.95. Mean inference latency was 189.272 ms/image (median 186.949 ms; range 110.991–314.973 ms). Peak process RSS during the complete evaluation was 947.76 MB; this includes runtime, model, and retained evaluation data, not just model weights. The COCO polygon masks were rasterized with PIL for scoring. Negative detections are not ground-truth verified.

The segmentation switch remains disabled by default: these independent held-out mask scores are weak, the dataset is limited, and the model repository does not state a license. The output mask is a pixel region only and must not be interpreted as physical depth.
