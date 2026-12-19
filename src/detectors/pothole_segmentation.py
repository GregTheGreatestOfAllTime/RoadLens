"""Ultralytics adapter for the pothole instance-segmentation checkpoint."""

from collections.abc import Callable, Mapping
import math
from pathlib import Path
from typing import Any

from .types import Detection


POTHOLE_SEGMENTATION_CLASS_MAPPING = {"pothole": "D40"}
ModelFactory = Callable[[str], Any]


class PotholeSegmentationAdapter:
    """Return pothole detections with binary masks in original-image geometry."""

    def __init__(
        self,
        checkpoint: Path,
        canonical_classes: Mapping[str, int],
        class_mapping: Mapping[str, str] = POTHOLE_SEGMENTATION_CLASS_MAPPING,
        confidence_threshold: float = 0.25,
        model_factory: ModelFactory | None = None,
    ) -> None:
        self.checkpoint = Path(checkpoint)
        if not self.checkpoint.is_file():
            raise FileNotFoundError(
                f"Pothole segmentation checkpoint does not exist: {self.checkpoint}"
            )
        if (isinstance(confidence_threshold, bool)
                or not isinstance(confidence_threshold, (int, float))
                or not math.isfinite(confidence_threshold)
                or not 0 <= confidence_threshold <= 1):
            raise ValueError("confidence_threshold must be finite and in [0, 1]")
        if dict(class_mapping) != POTHOLE_SEGMENTATION_CLASS_MAPPING:
            raise ValueError("Pothole segmentation mapping must map pothole to D40")
        if "D40" not in canonical_classes:
            raise ValueError("Canonical RoadLens classes do not include D40")

        self.name = "pothole_segmentation"
        self.canonical_classes = dict(canonical_classes)
        self.class_mapping = dict(class_mapping)
        self.confidence_threshold = float(confidence_threshold)
        factory = model_factory or self._ultralytics_factory
        try:
            self.model = factory(str(self.checkpoint))
        except RuntimeError as error:
            raise RuntimeError(
                "Failed to load pothole segmentation checkpoint "
                f"{self.checkpoint}: {error}"
            ) from error
        if getattr(self.model, "task", None) != "segment":
            raise ValueError(
                "Pothole segmentation checkpoint must expose task='segment'"
            )
        self.source_names_by_id = self._inspect_model_names(
            getattr(self.model, "names", None)
        )
        if set(self.source_names_by_id.values()) != set(self.class_mapping):
            raise ValueError(
                "Loaded pothole segmentation checkpoint names do not match the "
                f"configured mapping: {self.source_names_by_id}"
            )
        self.class_id = self.canonical_classes["D40"]

    @staticmethod
    def _ultralytics_factory(checkpoint: str) -> Any:
        from ultralytics import YOLO

        return YOLO(checkpoint)

    @staticmethod
    def _inspect_model_names(names: Any) -> dict[int, str]:
        if names is None:
            raise ValueError("Pothole segmentation checkpoint has no model.names")
        if isinstance(names, Mapping):
            try:
                indexed = {int(class_id): str(name) for class_id, name in names.items()}
            except (TypeError, ValueError) as error:
                raise ValueError(
                    "Checkpoint model.names must use integer class IDs"
                ) from error
        else:
            indexed = {index: str(name) for index, name in enumerate(names)}
        if not indexed or sorted(indexed) != list(range(len(indexed))):
            raise ValueError("Checkpoint model.names IDs must be contiguous from zero")
        if len(set(indexed.values())) != len(indexed):
            raise ValueError("Checkpoint model.names contains duplicate labels")
        return indexed

    @staticmethod
    def _validate_box(
        coordinates: tuple[float, float, float, float],
        original_shape: tuple[int, int],
    ) -> None:
        if len(original_shape) != 2 or min(original_shape) <= 0:
            raise ValueError("Segmentation result has an invalid original image shape")
        height, width = original_shape
        x1, y1, x2, y2 = coordinates
        tolerance = 1e-3
        if (not all(math.isfinite(value) for value in coordinates)
                or x1 < -tolerance or y1 < -tolerance
                or x2 > width + tolerance or y2 > height + tolerance
                or x2 < x1 or y2 < y1):
            raise ValueError(
                "Pothole segmentation box is outside original-image pixel coordinates"
            )

    def predict(
        self,
        source: Any,
        *,
        imgsz: int = 640,
        conf: float | None = None,
        device: str | int | None = None,
    ) -> list[Detection]:
        try:
            threshold = (
                self.confidence_threshold if conf is None else float(conf)
            )
        except (TypeError, ValueError) as error:
            raise ValueError("conf must be finite and in [0, 1]") from error
        if (isinstance(conf, bool) or not math.isfinite(threshold)
                or not 0 <= threshold <= 1):
            raise ValueError("conf must be finite and in [0, 1]")
        if isinstance(imgsz, bool) or not isinstance(imgsz, int) or imgsz <= 0:
            raise ValueError("imgsz must be a positive integer")

        prediction_args: dict[str, Any] = {
            "source": str(source) if isinstance(source, Path) else source,
            "imgsz": imgsz,
            "conf": threshold,
            "iou": 0.45,
            "batch": 1,
            "verbose": False,
            "retina_masks": True,
        }
        if device is not None:
            prediction_args["device"] = device
        try:
            results = self.model.predict(**prediction_args)
        except (OSError, RuntimeError, ValueError) as error:
            raise RuntimeError(
                f"Pothole segmentation inference failed for {source!r}: {error}"
            ) from error
        if not results:
            raise RuntimeError(
                f"Pothole segmentation inference returned no result for {source!r}"
            )

        result = results[0]
        boxes = result.boxes
        if boxes is None or len(boxes) == 0:
            if result.masks is not None and len(result.masks.data) != 0:
                raise ValueError("Segmentation returned masks without bounding boxes")
            return []
        if result.masks is None:
            raise ValueError("Pothole segmentation returned boxes without masks")

        mask_data = result.masks.data
        if len(mask_data) != len(boxes):
            raise ValueError("Segmentation mask count does not match box count")
        original_shape = tuple(result.orig_shape)
        height, width = original_shape
        detections = []
        for index, box in enumerate(boxes):
            source_id = int(box.cls.item())
            try:
                source_name = self.source_names_by_id[source_id]
            except KeyError as error:
                raise ValueError(
                    f"Prediction contains unknown pothole class ID {source_id}"
                ) from error
            confidence = float(box.conf.item())
            coordinates = tuple(float(value) for value in box.xyxy[0].tolist())
            self._validate_box(coordinates, original_shape)

            mask = mask_data[index].detach().cpu().numpy()
            if mask.ndim != 2 or mask.shape != (height, width):
                raise ValueError(
                    "Pothole segmentation mask dimensions do not match the "
                    f"original image: expected {(height, width)}, got {mask.shape}"
                )
            mask = mask.astype(bool, copy=False)
            if not mask.any():
                raise ValueError("Pothole segmentation returned an empty instance mask")

            class_name = self.class_mapping[source_name]
            detections.append(Detection(
                class_id=self.class_id,
                class_name=class_name,
                confidence=confidence,
                bbox_xyxy=coordinates,
                mask=mask,
                model_sources=[self.name],
                model_confidences={self.name: confidence},
            ))
        return detections
