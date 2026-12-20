"""Visibility-aware opt-in routing for low-light enhancement."""

from dataclasses import dataclass
from pathlib import Path
from time import perf_counter
from typing import Literal
import math
import pickle

import cv2
import numpy as np

from .config import EnhancementConfig
from .retinexformer import (
    EnhancementMetadata,
    EnhancementResult,
    RetinexformerEnhancer,
    failed_enhancement_result,
)


Visibility = Literal["dark", "low_contrast", "normal"]


@dataclass(frozen=True)
class VisibilityAssessment:
    status: Visibility
    mean_luminance: float
    median_upper_luminance: float


def assess_visibility(
    image: np.ndarray, *, dark_luminance_threshold: float = 55.0
) -> VisibilityAssessment:
    """Classify low-light visibility; glare remains a separate audit signal."""
    if not isinstance(image, np.ndarray) or image.ndim != 3 or image.shape[2] != 3:
        raise ValueError("Visibility assessment requires an HxWx3 image.")
    if image.dtype != np.uint8:
        raise TypeError("Visibility assessment requires a uint8 BGR image.")
    if (
        isinstance(dark_luminance_threshold, bool)
        or not isinstance(dark_luminance_threshold, (int, float))
        or not math.isfinite(dark_luminance_threshold)
        or not 0 <= dark_luminance_threshold <= 255
    ):
        raise ValueError("dark_luminance_threshold must be finite and in [0, 255].")
    resized = cv2.resize(image, (320, 180), interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(resized, cv2.COLOR_BGR2GRAY)
    road = gray[90:162, 48:272]
    mean_luminance = float(road.mean())
    median_upper = float(np.median(gray[:70]))
    if mean_luminance < dark_luminance_threshold or median_upper < dark_luminance_threshold:
        status: Visibility = "dark"
    elif float(road.std()) < 12.0 or mean_luminance > 215.0:
        status = "low_contrast"
    else:
        status = "normal"
    return VisibilityAssessment(status, mean_luminance, median_upper)


class VisibilityAwareEnhancer:
    """Enhance dark frames only when enabled, or on an explicit manual request."""

    _FALLBACK_ERRORS = (
        FileNotFoundError,
        ImportError,
        OSError,
        EOFError,
        pickle.UnpicklingError,
        RuntimeError,
        TypeError,
        ValueError,
        KeyError,
        cv2.error,
    )

    def __init__(
        self,
        config: EnhancementConfig,
        *,
        enhancer: RetinexformerEnhancer | None = None,
    ) -> None:
        self.config = config
        self.enhancer = enhancer or RetinexformerEnhancer(config)

    @staticmethod
    def _read_image(source: np.ndarray | str | Path) -> np.ndarray:
        if isinstance(source, np.ndarray):
            return source
        if isinstance(source, (str, Path)):
            image = cv2.imread(str(source), cv2.IMREAD_COLOR)
            if image is None:
                raise FileNotFoundError(f"Could not read image: {source}")
            return image
        raise TypeError("Enhancement source must be a BGR image array or image path.")

    def process(
        self,
        source: np.ndarray | str | Path,
        *,
        manual: bool = False,
    ) -> EnhancementResult:
        started = perf_counter()
        checkpoint = self.config.checkpoint_name
        if not self.config.enabled and not manual:
            return EnhancementResult(
                source,
                EnhancementMetadata(
                    checkpoint=checkpoint,
                    preprocessing_mode=self.config.preprocessing_mode,
                    applied=False,
                    reason="disabled",
                    elapsed_seconds=0.0,
                ),
            )

        visibility: str | None = None
        try:
            image = self._read_image(source)
            assessment = assess_visibility(
                image,
                dark_luminance_threshold=self.config.dark_luminance_threshold,
            )
            visibility = assessment.status
            if not manual and visibility != "dark":
                return EnhancementResult(
                    source,
                    EnhancementMetadata(
                        checkpoint=checkpoint,
                        preprocessing_mode=self.config.preprocessing_mode,
                        applied=False,
                        reason="not_dark",
                        elapsed_seconds=perf_counter() - started,
                        visibility=visibility,
                    ),
                )
            enhanced = self.enhancer.enhance(image, color_order="BGR")
            return EnhancementResult(
                enhanced,
                EnhancementMetadata(
                    checkpoint=checkpoint,
                    preprocessing_mode=self.config.preprocessing_mode,
                    applied=True,
                    reason="manual_override" if manual else "dark_frame",
                    elapsed_seconds=perf_counter() - started,
                    visibility=visibility,
                ),
            )
        except self._FALLBACK_ERRORS as error:
            return failed_enhancement_result(
                source,
                self.config,
                error,
                visibility=visibility,
                started_at=started,
            )
