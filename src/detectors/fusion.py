"""Class-aware fusion for independent RoadLens object detectors."""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
import math
from pathlib import Path
from typing import Any
import warnings

from .config import FUSION_MODEL_NAMES, PipelineConfig, SWITCHES
from .registry import ModelRegistry, create_default_registry
from .types import Detection, Detector


MODEL_PRIORITY = ("primary", "rdd", "pothole", "p2_pothole")


@dataclass
class FusionResult:
    """Fused detections and the independent predictions that produced them."""

    detections: list[Detection]
    individual_detections: dict[str, list[Detection]]
    enhancement: Any | None = None


class DetectionFusion:
    """Merge same-class boxes by IoU without comparing model confidence scales."""

    def __init__(
        self,
        canonical_classes: Mapping[str, int],
        confidence_thresholds: Mapping[str, float],
        iou_threshold: float = 0.55,
    ) -> None:
        if not canonical_classes:
            raise ValueError("canonical_classes must not be empty")
        self.canonical_classes = dict(canonical_classes)
        self.confidence_thresholds = dict(confidence_thresholds)
        unknown = set(self.confidence_thresholds) - set(MODEL_PRIORITY)
        if unknown:
            raise ValueError(f"Unknown fusion detector names: {sorted(unknown)}")
        for name, threshold in self.confidence_thresholds.items():
            self._validate_threshold(threshold, f"confidence threshold for {name!r}")
        self._validate_iou_threshold(iou_threshold)
        self.iou_threshold = float(iou_threshold)
        self.class_ids = {class_id: name for name, class_id in self.canonical_classes.items()}

    @staticmethod
    def _validate_threshold(value: float, description: str) -> None:
        if (isinstance(value, bool) or not isinstance(value, (int, float))
                or not math.isfinite(value) or not 0 <= value <= 1):
            raise ValueError(f"{description} must be finite and in [0, 1]")

    @staticmethod
    def _validate_iou_threshold(value: float) -> None:
        if (isinstance(value, bool) or not isinstance(value, (int, float))
                or not math.isfinite(value) or not 0 < value <= 1):
            raise ValueError("IoU threshold must be finite and in (0, 1]")

    @staticmethod
    def _iou(
        first: tuple[float, float, float, float],
        second: tuple[float, float, float, float],
    ) -> float:
        left = max(first[0], second[0])
        top = max(first[1], second[1])
        right = min(first[2], second[2])
        bottom = min(first[3], second[3])
        intersection = max(0.0, right - left) * max(0.0, bottom - top)
        first_area = max(0.0, first[2] - first[0]) * max(0.0, first[3] - first[1])
        second_area = max(0.0, second[2] - second[0]) * max(0.0, second[3] - second[1])
        union = first_area + second_area - intersection
        return intersection / union if union > 0 else 0.0

    @staticmethod
    def _mean_box(
        detections: Sequence[Detection],
    ) -> tuple[float, float, float, float]:
        count = len(detections)
        return tuple(
            sum(detection.bbox_xyxy[index] for detection in detections) / count
            for index in range(4)
        )

    def _normalize_detection(self, source: str, detection: Detection) -> Detection:
        if not isinstance(detection, Detection):
            raise TypeError(f"{source!r} predictions must be Detection instances")
        expected_name = self.class_ids.get(detection.class_id)
        if expected_name is None or expected_name != detection.class_name:
            raise ValueError(
                f"Detection class {detection.class_id}:{detection.class_name} "
                "does not match the canonical RoadLens mapping"
            )
        x1, y1, x2, y2 = detection.bbox_xyxy
        if x2 < x1 or y2 < y1:
            raise ValueError("Detection boxes must use ordered xyxy coordinates")
        if detection.model_sources and set(detection.model_sources) != {source}:
            raise ValueError(
                f"Detection provenance {detection.model_sources} does not match {source!r}"
            )
        if detection.model_confidences and set(detection.model_confidences) != {source}:
            raise ValueError(
                f"Detection confidence provenance does not match {source!r}"
            )
        confidence = detection.model_confidences.get(source, detection.confidence)
        if not math.isfinite(confidence) or not 0 <= confidence <= 1:
            raise ValueError(f"Confidence from {source!r} must be finite and in [0, 1]")
        return Detection(
            class_id=detection.class_id,
            class_name=detection.class_name,
            confidence=confidence,
            bbox_xyxy=detection.bbox_xyxy,
            mask=detection.mask,
            model_sources=[source],
            model_confidences={source: confidence},
            track_id=detection.track_id,
            visibility_status=detection.visibility_status,
            review_status=detection.review_status,
            model_agreement_count=1,
            mask_source=detection.mask_source,
        )

    def fuse(
        self,
        detections_by_model: Mapping[str, Sequence[Detection]],
    ) -> list[Detection]:
        """Fuse independent detections; one prediction per model per output box."""
        unknown = set(detections_by_model) - set(MODEL_PRIORITY)
        if unknown:
            raise ValueError(f"Unsupported fusion detector names: {sorted(unknown)}")

        candidates: dict[str, list[Detection]] = {}
        for source in MODEL_PRIORITY:
            if source not in detections_by_model:
                continue
            if source not in self.confidence_thresholds:
                raise ValueError(f"No confidence threshold is configured for {source!r}")
            threshold = self.confidence_thresholds[source]
            source_detections = []
            for detection in detections_by_model[source]:
                normalized = self._normalize_detection(source, detection)
                if normalized.confidence >= threshold:
                    source_detections.append(normalized)
            candidates[source] = source_detections

        clusters: list[dict[str, Detection]] = []
        for source in MODEL_PRIORITY:
            source_candidates = candidates.get(source, [])
            if not source_candidates:
                continue
            if not clusters:
                clusters.extend({source: detection} for detection in source_candidates)
                continue

            edges: list[tuple[float, int, int]] = []
            for cluster_index, cluster in enumerate(clusters):
                if source in cluster:
                    continue
                cluster_box = self._mean_box(list(cluster.values()))
                cluster_class = next(iter(cluster.values())).class_id
                for detection_index, detection in enumerate(source_candidates):
                    if detection.class_id != cluster_class:
                        continue
                    overlap = self._iou(cluster_box, detection.bbox_xyxy)
                    if overlap >= self.iou_threshold:
                        edges.append((-overlap, cluster_index, detection_index))

            matched_clusters: set[int] = set()
            matched_detections: set[int] = set()
            for _, cluster_index, detection_index in sorted(edges):
                if cluster_index in matched_clusters or detection_index in matched_detections:
                    continue
                clusters[cluster_index][source] = source_candidates[detection_index]
                matched_clusters.add(cluster_index)
                matched_detections.add(detection_index)

            clusters.extend(
                {source: detection}
                for index, detection in enumerate(source_candidates)
                if index not in matched_detections
            )

        return [self._merge_cluster(cluster) for cluster in clusters]

    def _merge_cluster(self, cluster: Mapping[str, Detection]) -> Detection:
        sources = [name for name in MODEL_PRIORITY if name in cluster]
        representative = cluster[sources[0]]
        source_detections = [cluster[name] for name in sources]
        model_confidences = {
            name: cluster[name].model_confidences[name] for name in sources
        }
        mask_source = next(
            (cluster[name].mask_source or name for name in sources
             if cluster[name].mask is not None),
            None,
        )
        mask_detection = next(
            (cluster[name] for name in sources if cluster[name].mask is not None),
            None,
        )
        return Detection(
            class_id=representative.class_id,
            class_name=representative.class_name,
            confidence=representative.confidence,
            bbox_xyxy=self._mean_box(source_detections),
            mask=mask_detection.mask if mask_detection else None,
            model_sources=sources,
            model_confidences=model_confidences,
            track_id=representative.track_id,
            visibility_status=representative.visibility_status,
            review_status=representative.review_status,
            model_agreement_count=len(sources),
            mask_source=mask_source,
        )

    def attach_segmentation_masks(
        self,
        detections: Sequence[Detection],
        segmentation_detections: Sequence[Detection],
        *,
        iou_threshold: float | None = None,
        mask_source: str = "pothole_segmentation",
    ) -> list[Detection]:
        """Attach matched D40 masks without changing detection scores or provenance."""
        threshold = self.iou_threshold if iou_threshold is None else iou_threshold
        self._validate_iou_threshold(threshold)
        pothole_id = self.canonical_classes.get("D40")
        masks = [
            detection for detection in segmentation_detections
            if detection.class_name == "D40"
            and detection.class_id == pothole_id
            and detection.mask is not None
        ]
        edges: list[tuple[float, int, int]] = []
        for detection_index, detection in enumerate(detections):
            if (detection.class_name != "D40" or detection.class_id != pothole_id
                    or detection.mask is not None):
                continue
            for mask_index, mask_detection in enumerate(masks):
                overlap = self._iou(detection.bbox_xyxy, mask_detection.bbox_xyxy)
                if overlap >= threshold:
                    edges.append((-overlap, detection_index, mask_index))

        matches: dict[int, int] = {}
        used_masks: set[int] = set()
        for _, detection_index, mask_index in sorted(edges):
            if detection_index in matches or mask_index in used_masks:
                continue
            matches[detection_index] = mask_index
            used_masks.add(mask_index)

        result = list(detections)
        for detection_index, mask_index in matches.items():
            result[detection_index] = replace(
                detections[detection_index],
                mask=masks[mask_index].mask,
                mask_source=mask_source,
            )
        return result


class FusedDetector:
    """Run selected adapters independently, then return fused detections."""

    name = "fused"

    def __init__(
        self,
        detectors: Mapping[str, Detector],
        canonical_classes: Mapping[str, int],
        confidence_thresholds: Mapping[str, float],
        iou_threshold: float = 0.55,
        segmentation_detector: Detector | None = None,
        segmentation_threshold: float | None = None,
        enhancer: Any | None = None,
    ) -> None:
        if "primary" not in detectors:
            raise ValueError("FusedDetector requires the primary YOLO11 detector")
        unknown = set(detectors) - set(FUSION_MODEL_NAMES)
        if unknown:
            raise ValueError(f"Unsupported fused detector names: {sorted(unknown)}")
        missing_thresholds = set(detectors) - set(confidence_thresholds)
        if missing_thresholds:
            raise ValueError(
                f"Missing confidence thresholds for detectors: {sorted(missing_thresholds)}"
            )
        for name, detector in detectors.items():
            if detector.name != name:
                raise ValueError(
                    f"Detector registry key {name!r} does not match {detector.name!r}"
                )
        if segmentation_detector is not None:
            if segmentation_detector.name != "pothole_segmentation":
                raise ValueError("Mask detector must be named 'pothole_segmentation'")
            if segmentation_threshold is None:
                raise ValueError("A confidence threshold is required for segmentation")
            DetectionFusion._validate_threshold(
                segmentation_threshold, "segmentation confidence threshold"
            )

        self.detectors = {
            name: detectors[name] for name in MODEL_PRIORITY if name in detectors
        }
        self.confidence_thresholds = dict(confidence_thresholds)
        self.segmentation_detector = segmentation_detector
        self.segmentation_threshold = segmentation_threshold
        self.enhancer = enhancer
        self.last_enhancement: Any | None = None
        self.fusion = DetectionFusion(
            canonical_classes, self.confidence_thresholds, iou_threshold
        )

    def predict_with_individuals(
        self,
        source: Any,
        *,
        imgsz: int = 640,
        conf: float | None = None,
        device: str | int | None = None,
        manual_enhancement: bool = False,
    ) -> FusionResult:
        if conf is not None:
            DetectionFusion._validate_threshold(conf, "conf")
        if not isinstance(manual_enhancement, bool):
            raise TypeError("manual_enhancement must be a boolean")
        enhancement_metadata = None
        if self.enhancer is not None:
            enhancement = self.enhancer.process(source, manual=manual_enhancement)
            source = enhancement.image
            enhancement_metadata = enhancement.metadata
        elif manual_enhancement:
            raise ValueError("Manual enhancement was requested but no enhancer is configured")
        self.last_enhancement = enhancement_metadata

        individual: dict[str, list[Detection]] = {}
        for name, detector in self.detectors.items():
            threshold = (
                self.confidence_thresholds[name] if conf is None else float(conf)
            )
            individual[name] = detector.predict(
                source, imgsz=imgsz, conf=threshold, device=device
            )

        fusion = self.fusion
        if conf is not None:
            fusion = DetectionFusion(
                self.fusion.canonical_classes,
                {name: float(conf) for name in individual},
                self.fusion.iou_threshold,
            )
        fused = fusion.fuse(individual)
        if self.segmentation_detector is not None:
            segmentation = self.segmentation_detector.predict(
                source,
                imgsz=imgsz,
                conf=self.segmentation_threshold,
                device=device,
            )
            individual["pothole_segmentation"] = segmentation
            fused = fusion.attach_segmentation_masks(fused, segmentation)
        return FusionResult(
            detections=fused,
            individual_detections=individual,
            enhancement=enhancement_metadata,
        )

    def predict(
        self,
        source: Any,
        *,
        imgsz: int = 640,
        conf: float | None = None,
        device: str | int | None = None,
        manual_enhancement: bool = False,
    ) -> list[Detection]:
        return self.predict_with_individuals(
            source,
            imgsz=imgsz,
            conf=conf,
            device=device,
            manual_enhancement=manual_enhancement,
        ).detections


def build_fused_detector(
    config: PipelineConfig,
    registry: ModelRegistry | None = None,
) -> FusedDetector:
    """Build configured fusion; missing optional checkpoints are reported and skipped."""
    registry = registry or create_default_registry()
    detectors: dict[str, Detector] = {}
    for name in config.fusion.models:
        if name != "primary" and config.models[name].checkpoint is None:
            warnings.warn(
                f"Optional {name!r} detector is unavailable because no checkpoint "
                "is configured",
                RuntimeWarning,
                stacklevel=2,
            )
            continue
        try:
            detectors[name] = registry.load(name, config)
        except FileNotFoundError as error:
            if name == "primary":
                raise
            warnings.warn(
                f"Optional {name!r} detector is unavailable because its checkpoint "
                f"is missing: {error}",
                RuntimeWarning,
                stacklevel=2,
            )
    if "primary" not in detectors:
        raise FileNotFoundError("Primary YOLO11 checkpoint is unavailable")

    segmentation_detector = None
    segmentation_threshold = None
    if config.switches[SWITCHES["pothole_segmentation"]]:
        segmentation_checkpoint = config.models["pothole_segmentation"].checkpoint
        if segmentation_checkpoint is None:
            warnings.warn(
                "Optional pothole segmentation model is unavailable because no "
                "checkpoint is configured",
                RuntimeWarning,
                stacklevel=2,
            )
        else:
            try:
                segmentation_detector = registry.load("pothole_segmentation", config)
                segmentation_threshold = config.models[
                    "pothole_segmentation"
                ].confidence_threshold
            except FileNotFoundError as error:
                warnings.warn(
                    f"Optional pothole segmentation model is unavailable because its "
                    f"checkpoint is missing: {error}",
                    RuntimeWarning,
                    stacklevel=2,
                )

    return FusedDetector(
        detectors=detectors,
        canonical_classes=config.canonical_classes,
        confidence_thresholds=config.fusion.confidence_thresholds,
        iou_threshold=config.fusion.iou_threshold,
        segmentation_detector=segmentation_detector,
        segmentation_threshold=segmentation_threshold,
        enhancer=_build_enhancer(config),
    )


def _build_enhancer(config: PipelineConfig) -> Any:
    from ..enhancement.config import EnhancementConfig
    from ..enhancement.visibility import VisibilityAwareEnhancer

    return VisibilityAwareEnhancer(
        EnhancementConfig.from_pipeline_config(config)
    )
