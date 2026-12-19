# Specialist pothole checkpoint

- Source repository: [Harisanth/Pothole-Finetuned-YOLOv8](https://huggingface.co/Harisanth/Pothole-Finetuned-YOLOv8)
- Pinned repository revision: `30a4d21de50998dbfa7cc79abb0d7a0d4aa71a4d`
- Filename: `best.pt`
- Download method: `huggingface_hub==0.36.2`, `hf_hub_download`, anonymous public access
- Checkpoint SHA-256: `8542745fa3e4f7ee0d03d8320443c6161747ba4658d2bbd770ee93abf7a7701a`
- Hub license metadata: MIT; no `LICENSE` file is listed in the model repository

## Metadata verification

The model card/config advertise a YOLOv8m single-class pothole detector, input size 640, confidence 0.28, and IoU 0.5. Loading the supplied checkpoint with the installed Ultralytics API reports `task=detect` and `model.names={0: "pothole"}`.

The loaded model has 11,135,987 parameters with `depth_multiple=0.33` and `width_multiple=0.5`. This is inconsistent with the repository's advertised YOLOv8m size of about 25.5M parameters and is closer to the smaller YOLOv8s configuration. The user approved proceeding with this exact checkpoint; the discrepancy is recorded rather than hidden.

The Hub model metadata declares MIT, while the model card says the weights are provided as-is for research and commercial use. No full license text is included in the repository file listing. Confirm licensing with the publisher before redistribution. The project `LICENSE` has not been changed and still leaves the project's software license unresolved.

## RoadLens mapping

The verified source label `pothole` maps to RoadLens class `D40`. The adapter preserves the original confidence, records the source as `pothole`, and returns `xyxy` in original-image pixels.

## Six-image smoke-test investigation

The six shared sample images have no authoritative pothole labels. Visual review found three with no apparent pothole (`India_000006.jpg`, `India_000009.jpg`, and `India_000015.jpg`) and three ambiguous road patches/shadows (`India_000004.jpg`, `India_000008.jpg`, and `India_000013.jpg`); the latter were not treated as negatives.

On CPU, the unchanged checkpoint/configuration produced 4 detections across 3 images at confidence 0.05, 1 detection at 0.10, and none at 0.20 or 0.28. The default remains 0.28. The four lowest-threshold detections were on images 006, 008, and 013; the threshold-0.10 detection was on image 008. These unverified detections explain the default zero-count by confidence filtering but do not establish whether the ambiguous images contain potholes. Full per-image outputs are saved in `results/benchmarks/pothole-yolov8m/threshold_sweep.json`.
