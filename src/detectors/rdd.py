"""Ultralytics adapter for the pretrained RDD2022 YOLOv8s detector."""

from collections.abc import Callable, Mapping
import math
from pathlib import Path
from typing import Any

from .types import Detection


RDD2022_CLASS_MAPPING = {
    "longitudinal_crack": "D00",
    "transverse_crack": "D10",
    "alligator_crack": "D20",
    "pothole": "D40",
}

ModelFactory = Callable[[str], Any]


class RDD2022YOLOAdapter:
    """Map named RDD2022 classes into RoadLens without fusing predictions."""

    def __init__(
        self,
        checkpoint: Path,
        canonical_classes: Mapping[str, int],
        class_mapping: Mapping[str, str] = RDD2022_CLASS_MAPPING,
        confidence_threshold: float = 0.25,
        model_factory: ModelFactory | None = None,
    ) -> None:
        self.checkpoint = Path(checkpoint)
        if not self.checkpoint.is_file():
            raise FileNotFoundError(
                f"RDD2022 YOLOv8s checkpoint does not exist: {self.checkpoint}"
            )
        if (isinstance(confidence_threshold, bool)
                or not math.isfinite(confidence_threshold)
                or not 0 <= confidence_threshold <= 1):
            raise ValueError("confidence_threshold must be finite and in [0, 1]")
        if dict(class_mapping) != RDD2022_CLASS_MAPPING:
            raise ValueError("RDD2022 class mapping must use the verified four-class map")
        if any(name not in canonical_classes for name in class_mapping.values()):
            raise ValueError("RDD2022 mapping contains an unknown RoadLens class")

        self.name = "rdd"
        self.canonical_classes = dict(canonical_classes)
        self.class_mapping = dict(class_mapping)
        self.confidence_threshold = float(confidence_threshold)
        factory = model_factory or self._ultralytics_factory
        self.model = factory(str(self.checkpoint))
        self.source_names_by_id = self._inspect_model_names(self.model.names)
        if set(self.source_names_by_id.values()) != set(self.class_mapping):
            raise ValueError(
                "Loaded RDD2022 checkpoint names do not match the configured class mapping: "
                f"{self.source_names_by_id}"
            )
        self.class_ids = {
            roadlens_name: self.canonical_classes[roadlens_name]
            for roadlens_name in self.class_mapping.values()
        }

    @staticmethod
    def _ultralytics_factory(checkpoint: str) -> Any:
        from ultralytics import YOLO

        return YOLO(checkpoint)

    @staticmethod
    def _inspect_model_names(names: Any) -> dict[int, str]:
        if isinstance(names, Mapping):
            try:
                indexed = {int(class_id): str(name) for class_id, name in names.items()}
            except (TypeError, ValueError) as error:
                raise ValueError("Checkpoint model.names must use integer class IDs") from error
        else:
            indexed = {index: str(name) for index, name in enumerate(names)}
        if not indexed or sorted(indexed) != list(range(len(indexed))):
            raise ValueError("Checkpoint model.names must have contiguous class IDs from zero")
        if len(set(indexed.values())) != len(indexed):
            raise ValueError("Checkpoint model.names contains duplicate labels")
        return indexed

    @staticmethod
    def _validate_original_image_box(
        coordinates: tuple[float, float, float, float],
        original_shape: tuple[int, int],
    ) -> None:
        height, width = original_shape
        x1, y1, x2, y2 = coordinates
        tolerance = 1e-3
        if (x1 < -tolerance or y1 < -tolerance
                or x2 > width + tolerance or y2 > height + tolerance
                or x2 < x1 or y2 < y1):
            raise ValueError(
                "RDD2022 prediction box is outside original-image pixel coordinates"
            )

    def predict(
        self,
        source: Any,
        *,
        imgsz: int = 640,
        conf: float | None = None,
        device: str | int | None = None,
    ) -> list[Detection]:
        threshold = self.confidence_threshold if conf is None else float(conf)
        if not math.isfinite(threshold) or not 0 <= threshold <= 1:
            raise ValueError("conf must be finite and in [0, 1]")
        prediction_args: dict[str, Any] = {
            "source": str(source) if isinstance(source, Path) else source,
            "imgsz": imgsz,
            "conf": threshold,
            "batch": 1,
            "verbose": False,
        }
        if device is not None:
            prediction_args["device"] = device
        result = self.model.predict(**prediction_args)[0]
        if result.boxes is None:
            return []

        detections = []
        for box in result.boxes:
            source_id = int(box.cls.item())
            try:
                source_name = self.source_names_by_id[source_id]
            except KeyError as error:
                raise ValueError(
                    f"Prediction contains unknown RDD2022 class ID {source_id}"
                ) from error
            class_name = self.class_mapping[source_name]
            confidence = float(box.conf.item())
            coordinates = tuple(float(value) for value in box.xyxy[0].tolist())
            self._validate_original_image_box(coordinates, result.orig_shape)
            detections.append(Detection(
                class_id=self.class_ids[class_name],
                class_name=class_name,
                confidence=confidence,
                bbox_xyxy=coordinates,
                model_sources=[self.name],
                model_confidences={self.name: confidence},
            ))
        return detections
