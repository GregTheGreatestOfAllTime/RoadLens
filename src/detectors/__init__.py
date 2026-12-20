"""Model adapters and registry for RoadLens detectors."""

from .config import FusionConfig, PipelineConfig, load_pipeline_config
from .fusion import (
    DetectionFusion,
    FusedDetector,
    FusionResult,
    build_fused_detector,
)
from .pothole import P2PotholeYOLOAdapter, PotholeYOLOAdapter
from .pothole_segmentation import PotholeSegmentationAdapter
from .rdd import RDD2022YOLOAdapter
from .registry import ModelRegistry, create_default_registry
from .types import Detection, Detector
from .yolo import YOLO11Adapter

__all__ = [
    "Detection",
    "DetectionFusion",
    "Detector",
    "FusedDetector",
    "FusionConfig",
    "FusionResult",
    "ModelRegistry",
    "PipelineConfig",
    "P2PotholeYOLOAdapter",
    "PotholeYOLOAdapter",
    "PotholeSegmentationAdapter",
    "RDD2022YOLOAdapter",
    "YOLO11Adapter",
    "create_default_registry",
    "build_fused_detector",
    "load_pipeline_config",
]
