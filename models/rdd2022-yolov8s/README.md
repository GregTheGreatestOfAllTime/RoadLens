# RDD2022 YOLOv8s checkpoint

- Source: [dronefreak/rdd2022-yolov8s](https://huggingface.co/dronefreak/rdd2022-yolov8s)
- Source revision: `9d1f0f8ed5c37c4a891bea0c6b1c59fd82e59691`
- Checkpoint filename: `best.pt`
- Architecture: Ultralytics YOLOv8s object detector, 11.2M parameters
- Model license stated on the model card: AGPL-3.0
- Dataset: RDD2022; the model card identifies the dataset images as CC BY-SA 4.0
- SHA-256: `94945fc2d4fe22f6c846109030e90411d342fafd86e63c7ac0aa396e364dfc55`

The checkpoint's inspected `model.names` is `{0: longitudinal_crack, 1: transverse_crack, 2: alligator_crack, 3: pothole}`. RoadLens maps these names to D00, D10, D20, and D40 respectively. D01 and D44 remain primary-detector classes and are not emitted by this four-class model.

The weight file is not a license grant for the dataset or a determination of obligations for this project. The project `LICENSE` currently leaves its software-license selection unresolved. Review the model, Ultralytics, and dataset license terms before redistribution.
