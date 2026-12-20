"""Validated configuration for the staged detector pipeline."""

from dataclasses import dataclass
import json
import math
from pathlib import Path
from typing import Mapping


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG_PATH = PROJECT_ROOT / "configs" / "detectors.json"
DEFAULT_CLASSES_PATH = PROJECT_ROOT / "configs" / "classes.json"

SWITCHES = {
    "primary": "use_primary_detector",
    "rdd": "use_rdd_detector",
    "pothole": "use_pothole_detector",
    "p2_pothole": "use_p2_pothole_detector",
    "pothole_segmentation": "use_pothole_segmentation",
    "retinexformer": "use_retinexformer",
}
DETECTOR_NAMES = ("primary", "rdd", "pothole", "p2_pothole", "pothole_segmentation")
FUSION_MODEL_NAMES = ("primary", "rdd", "pothole", "p2_pothole")
ROADLENS_CLASSES = {
    "D00": 0,
    "D01": 1,
    "D10": 2,
    "D20": 3,
    "D40": 4,
    "D44": 5,
}


@dataclass(frozen=True)
class ModelConfig:
    name: str
    checkpoint: str | None
    confidence_threshold: float | None
    class_mapping: Mapping[str, str]


@dataclass(frozen=True)
class FusionConfig:
    models: tuple[str, ...]
    iou_threshold: float
    confidence_thresholds: Mapping[str, float]


@dataclass(frozen=True)
class PipelineConfig:
    switches: Mapping[str, bool]
    models: Mapping[str, ModelConfig]
    canonical_classes: Mapping[str, int]
    fusion: FusionConfig
    project_root: Path


def load_pipeline_config(
    config_path: Path = DEFAULT_CONFIG_PATH,
    classes_path: Path = DEFAULT_CLASSES_PATH,
) -> PipelineConfig:
    """Load pipeline switches, model mappings, and canonical RoadLens labels."""
    config_path = Path(config_path)
    classes_path = Path(classes_path)
    with config_path.open(encoding="utf-8") as stream:
        raw = json.load(stream)
    with classes_path.open(encoding="utf-8") as stream:
        raw_classes = json.load(stream)

    if not isinstance(raw_classes, dict) or not raw_classes:
        raise ValueError("Canonical classes must be a non-empty JSON object")
    if any(not isinstance(name, str) or not isinstance(class_id, int)
           for name, class_id in raw_classes.items()):
        raise ValueError("Canonical classes must map names to integer IDs")
    canonical_classes = dict(raw_classes)
    if sorted(canonical_classes.values()) != list(range(len(canonical_classes))):
        raise ValueError("Canonical class IDs must be contiguous and start at zero")
    if canonical_classes != ROADLENS_CLASSES:
        raise ValueError("Canonical RoadLens classes and IDs must remain unchanged")

    if not isinstance(raw, dict):
        raise ValueError("Detector configuration must be a JSON object")
    raw_switches = raw.get("switches")
    if not isinstance(raw_switches, dict) or set(raw_switches) != set(SWITCHES.values()):
        raise ValueError(f"Switches must define exactly: {', '.join(SWITCHES.values())}")
    if any(not isinstance(value, bool) for value in raw_switches.values()):
        raise ValueError("All detector switches must be boolean")

    raw_models = raw.get("models")
    if not isinstance(raw_models, dict) or set(raw_models) != set(SWITCHES):
        raise ValueError(f"Models must define exactly: {', '.join(SWITCHES)}")

    models: dict[str, ModelConfig] = {}
    for name in SWITCHES:
        item = raw_models[name]
        if not isinstance(item, dict):
            raise ValueError(f"Model configuration for {name!r} must be an object")
        checkpoint = item.get("checkpoint")
        if checkpoint is not None and not isinstance(checkpoint, str):
            raise ValueError(f"Checkpoint for {name!r} must be a path or null")

        threshold = item.get("confidence_threshold")
        if name in DETECTOR_NAMES:
            if isinstance(threshold, bool) or not isinstance(threshold, (int, float)):
                raise ValueError(f"Model {name!r} requires a confidence threshold")
            threshold = float(threshold)
            if not math.isfinite(threshold) or not 0 <= threshold <= 1:
                raise ValueError(f"Confidence threshold for {name!r} must be in [0, 1]")
        elif threshold is not None:
            raise ValueError("Retinexformer does not have a detection confidence threshold")

        mapping = item.get("class_mapping")
        if not isinstance(mapping, dict) or any(
            not isinstance(source, str) or not isinstance(target, str)
            for source, target in mapping.items()
        ):
            raise ValueError(f"Class mapping for {name!r} must map strings to strings")
        if any(target not in canonical_classes for target in mapping.values()):
            raise ValueError(f"Class mapping for {name!r} contains an unknown RoadLens label")
        if name == "primary" and mapping != {label: label for label in canonical_classes}:
            raise ValueError("Primary class mapping must preserve all canonical RoadLens labels")
        models[name] = ModelConfig(
            name=name,
            checkpoint=checkpoint,
            confidence_threshold=threshold,
            class_mapping=dict(mapping),
        )

    raw_fusion = raw.get("fusion", {})
    if not isinstance(raw_fusion, dict):
        raise ValueError("Fusion configuration must be a JSON object")
    iou_threshold = raw_fusion.get("iou_threshold", 0.55)
    if (isinstance(iou_threshold, bool)
            or not isinstance(iou_threshold, (int, float))
            or not math.isfinite(iou_threshold)
            or not 0 < iou_threshold <= 1):
        raise ValueError("Fusion IoU threshold must be finite and in (0, 1]")
    selected_models = raw_fusion.get("models", ["primary"])
    if (not isinstance(selected_models, list)
            or not selected_models
            or any(not isinstance(name, str) for name in selected_models)):
        raise ValueError("Fusion models must be a non-empty list of detector names")
    if len(set(selected_models)) != len(selected_models):
        raise ValueError("Fusion models must not contain duplicates")
    unknown_models = set(selected_models) - set(FUSION_MODEL_NAMES)
    if unknown_models:
        raise ValueError(
            f"Fusion contains unsupported detector names: {sorted(unknown_models)}"
        )
    if "primary" not in selected_models:
        raise ValueError("Fusion models must include the primary detector")
    disabled_models = [
        name for name in selected_models if not raw_switches[SWITCHES[name]]
    ]
    if disabled_models:
        raise ValueError(
            f"Fusion models are disabled by their detector switches: {disabled_models}"
        )
    raw_fusion_thresholds = raw_fusion.get("confidence_thresholds")
    if raw_fusion_thresholds is None:
        fusion_thresholds = {
            name: models[name].confidence_threshold
            for name in FUSION_MODEL_NAMES
        }
    else:
        if (not isinstance(raw_fusion_thresholds, dict)
                or set(raw_fusion_thresholds) != set(FUSION_MODEL_NAMES)):
            raise ValueError(
                "Fusion confidence thresholds must define exactly: "
                f"{', '.join(FUSION_MODEL_NAMES)}"
            )
        fusion_thresholds = {}
        for name, threshold in raw_fusion_thresholds.items():
            if (isinstance(threshold, bool)
                    or not isinstance(threshold, (int, float))
                    or not math.isfinite(threshold)
                    or not 0 <= threshold <= 1):
                raise ValueError(
                    f"Fusion confidence threshold for {name!r} must be finite and in [0, 1]"
                )
            fusion_thresholds[name] = float(threshold)

    project_root = config_path.resolve().parent.parent
    return PipelineConfig(
        switches=dict(raw_switches),
        models=models,
        canonical_classes=canonical_classes,
        fusion=FusionConfig(
            models=tuple(selected_models),
            iou_threshold=float(iou_threshold),
            confidence_thresholds=fusion_thresholds,
        ),
        project_root=project_root,
    )
