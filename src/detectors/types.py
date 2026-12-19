"""Shared detection types and detector interface."""

from dataclasses import dataclass, field
import math
from typing import Any, Protocol


@dataclass
class Detection:
    """A model-independent, canonical RoadLens detection."""

    class_id: int
    class_name: str
    confidence: float
    bbox_xyxy: tuple[float, float, float, float]
    mask: Any | None = None
    model_sources: list[str] = field(default_factory=list)
    model_confidences: dict[str, float] = field(default_factory=dict)
    track_id: str | int | None = None
    visibility_status: str = "unknown"
    review_status: str = "unreviewed"
    model_agreement_count: int = 1
    mask_source: str | None = None

    def __post_init__(self) -> None:
        if self.class_id < 0:
            raise ValueError("class_id must be nonnegative")
        if not self.class_name:
            raise ValueError("class_name must not be empty")
        self.confidence = float(self.confidence)
        if not math.isfinite(self.confidence) or not 0 <= self.confidence <= 1:
            raise ValueError("confidence must be finite and in [0, 1]")
        if len(self.bbox_xyxy) != 4:
            raise ValueError("bbox_xyxy must contain x1, y1, x2, and y2")
        self.bbox_xyxy = tuple(float(value) for value in self.bbox_xyxy)
        if not all(math.isfinite(value) for value in self.bbox_xyxy):
            raise ValueError("bbox_xyxy values must be finite")
        for source, confidence in self.model_confidences.items():
            value = float(confidence)
            if not math.isfinite(value) or not 0 <= value <= 1:
                raise ValueError(f"model confidence for {source!r} must be in [0, 1]")
            self.model_confidences[source] = value
        if (isinstance(self.model_agreement_count, bool)
                or not isinstance(self.model_agreement_count, int)
                or self.model_agreement_count < 1):
            raise ValueError("model_agreement_count must be a positive integer")
        if (self.mask_source is not None
                and (not isinstance(self.mask_source, str) or not self.mask_source)):
            raise ValueError("mask_source must be a non-empty string or None")


class Detector(Protocol):
    """Inference contract implemented by model-specific adapters."""

    name: str

    def predict(
        self,
        source: Any,
        *,
        imgsz: int = 640,
        conf: float | None = None,
        device: str | int | None = None,
    ) -> list[Detection]:
        """Return detections normalized to RoadLens classes."""
