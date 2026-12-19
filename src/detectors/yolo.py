"""Ultralytics YOLO adapter for the existing RoadLens primary checkpoint."""

from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any

from .types import Detection


ModelFactory = Callable[[str], Any]


class YOLO11Adapter:
    """Normalize YOLO11 predictions without changing the model inference call."""

    def __init__(
        self,
        checkpoint: Path,
        name: str,
        canonical_classes: Mapping[str, int],
        class_mapping: Mapping[str, str],
        confidence_threshold: float,
        model_factory: ModelFactory | None = None,
    ) -> None:
        self.checkpoint = Path(checkpoint)
        if not self.checkpoint.is_file():
            raise FileNotFoundError(f"YOLO checkpoint does not exist: {self.checkpoint}")
        if not 0 <= confidence_threshold <= 1:
            raise ValueError("confidence_threshold must be in [0, 1]")
        self.name = name
        self.canonical_classes = dict(canonical_classes)
        self.class_mapping = dict(class_mapping)
        self.confidence_threshold = float(confidence_threshold)
        factory = model_factory or self._ultralytics_factory
        self.model = factory(str(self.checkpoint))
        self._validate_class_mapping()

    @staticmethod
    def _ultralytics_factory(checkpoint: str) -> Any:
        from ultralytics import YOLO

        return YOLO(checkpoint)

    def _validate_class_mapping(self) -> None:
        names = self.model.names
        if isinstance(names, Mapping):
            source_names = {str(value) for value in names.values()}
        else:
            source_names = {str(value) for value in names}
        if set(self.class_mapping) != source_names:
            raise ValueError(
                "YOLO checkpoint classes do not match configured class-mapping keys"
            )
        mapped_names = set(self.class_mapping.values())
        expected_names = set(self.canonical_classes)
        if mapped_names != expected_names or len(self.class_mapping) != len(expected_names):
            raise ValueError(
                "Primary YOLO class mapping must cover each RoadLens class exactly once"
            )
        unknown = mapped_names - expected_names
        if unknown:
            raise ValueError(f"Unknown RoadLens classes in mapping: {sorted(unknown)}")
        self._class_ids = {
            name: self.canonical_classes[name] for name in self.class_mapping.values()
        }

    def predict(
        self,
        source: Any,
        *,
        imgsz: int = 640,
        conf: float | None = None,
        device: str | int | None = None,
    ) -> list[Detection]:
        threshold = self.confidence_threshold if conf is None else float(conf)
        if not 0 <= threshold <= 1:
            raise ValueError("conf must be in [0, 1]")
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

        model_names = self.model.names
        detections = []
        for box in result.boxes:
            source_id = int(box.cls.item())
            source_name = str(model_names[source_id])
            class_name = self.class_mapping[source_name]
            confidence = float(box.conf.item())
            coordinates = tuple(float(value) for value in box.xyxy[0].tolist())
            detections.append(Detection(
                class_id=self._class_ids[class_name],
                class_name=class_name,
                confidence=confidence,
                bbox_xyxy=coordinates,
                model_sources=[self.name],
                model_confidences={self.name: confidence},
            ))
        return detections
