"""Registry for constructing configured detector adapters."""

from collections.abc import Callable
from pathlib import Path
from typing import Mapping

from .config import DETECTOR_NAMES, SWITCHES, ModelConfig, PipelineConfig
from .pothole import P2PotholeYOLOAdapter, PotholeYOLOAdapter
from .pothole_segmentation import PotholeSegmentationAdapter
from .rdd import RDD2022YOLOAdapter
from .types import Detector
from .yolo import YOLO11Adapter


DetectorFactory = Callable[[ModelConfig, Mapping[str, int], Path], Detector]


class ModelRegistry:
    """Register detector factories and load configured detectors by name."""

    def __init__(self) -> None:
        self._factories: dict[str, DetectorFactory] = {}

    def register(self, name: str, factory: DetectorFactory) -> None:
        if not name:
            raise ValueError("Detector name must not be empty")
        if name in self._factories:
            raise ValueError(f"Detector {name!r} is already registered")
        self._factories[name] = factory

    def load(self, name: str, config: PipelineConfig) -> Detector:
        if name not in DETECTOR_NAMES:
            raise KeyError(f"Unknown detector name: {name}")
        if not config.switches[SWITCHES[name]]:
            raise ValueError(f"Detector {name!r} is disabled by configuration")
        if name not in self._factories:
            raise ValueError(f"No detector implementation is registered for {name!r}")
        model_config = config.models[name]
        if model_config.checkpoint is None:
            raise ValueError(f"No checkpoint is configured for detector {name!r}")
        return self._factories[name](
            model_config, config.canonical_classes, config.project_root
        )

    def load_enabled(self, config: PipelineConfig) -> dict[str, Detector]:
        """Load enabled detector implementations; enhancement is not a detector."""
        return {
            name: self.load(name, config)
            for name in DETECTOR_NAMES
            if config.switches[SWITCHES[name]]
        }


def create_default_registry() -> ModelRegistry:
    """Create the registry for the configured detector adapters."""
    registry = ModelRegistry()

    def load_primary(
        model_config: ModelConfig,
        canonical_classes: Mapping[str, int],
        project_root: Path,
    ) -> Detector:
        if model_config.confidence_threshold is None:
            raise ValueError("Primary detector requires a confidence threshold")
        if model_config.checkpoint is None:
            raise ValueError("Primary detector checkpoint is not configured")
        return YOLO11Adapter(
            checkpoint=project_root / model_config.checkpoint,
            name="primary",
            canonical_classes=canonical_classes,
            class_mapping=model_config.class_mapping,
            confidence_threshold=model_config.confidence_threshold,
        )

    registry.register("primary", load_primary)

    def load_rdd(
        model_config: ModelConfig,
        canonical_classes: Mapping[str, int],
        project_root: Path,
    ) -> Detector:
        if model_config.confidence_threshold is None:
            raise ValueError("RDD2022 detector requires a confidence threshold")
        if model_config.checkpoint is None:
            raise ValueError("RDD2022 detector checkpoint is not configured")
        return RDD2022YOLOAdapter(
            checkpoint=project_root / model_config.checkpoint,
            canonical_classes=canonical_classes,
            class_mapping=model_config.class_mapping,
            confidence_threshold=model_config.confidence_threshold,
        )

    registry.register("rdd", load_rdd)

    def load_pothole(
        model_config: ModelConfig,
        canonical_classes: Mapping[str, int],
        project_root: Path,
    ) -> Detector:
        if model_config.confidence_threshold is None:
            raise ValueError("Specialist pothole detector requires a confidence threshold")
        if model_config.checkpoint is None:
            raise ValueError("Specialist pothole checkpoint is not configured")
        return PotholeYOLOAdapter(
            checkpoint=project_root / model_config.checkpoint,
            canonical_classes=canonical_classes,
            class_mapping=model_config.class_mapping,
            confidence_threshold=model_config.confidence_threshold,
        )

    registry.register("pothole", load_pothole)

    def load_p2_pothole(
        model_config: ModelConfig,
        canonical_classes: Mapping[str, int],
        project_root: Path,
    ) -> Detector:
        if model_config.confidence_threshold is None:
            raise ValueError("P2 pothole detector requires a confidence threshold")
        if model_config.checkpoint is None:
            raise ValueError("P2 pothole checkpoint is not configured")
        return P2PotholeYOLOAdapter(
            checkpoint=project_root / model_config.checkpoint,
            canonical_classes=canonical_classes,
            class_mapping=model_config.class_mapping,
            confidence_threshold=model_config.confidence_threshold,
        )

    registry.register("p2_pothole", load_p2_pothole)

    def load_pothole_segmentation(
        model_config: ModelConfig,
        canonical_classes: Mapping[str, int],
        project_root: Path,
    ) -> Detector:
        if model_config.confidence_threshold is None:
            raise ValueError("Pothole segmentation requires a confidence threshold")
        if model_config.checkpoint is None:
            raise ValueError("Pothole segmentation checkpoint is not configured")
        return PotholeSegmentationAdapter(
            checkpoint=project_root / model_config.checkpoint,
            canonical_classes=canonical_classes,
            class_mapping=model_config.class_mapping,
            confidence_threshold=model_config.confidence_threshold,
        )

    registry.register("pothole_segmentation", load_pothole_segmentation)
    return registry
