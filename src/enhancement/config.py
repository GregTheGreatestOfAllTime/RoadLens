"""Configuration and pinned model metadata for Retinexformer enhancement."""

from dataclasses import dataclass
import math
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from src.detectors.config import PipelineConfig


HUGGINGFACE_REPOSITORY = "CaiYuanhao/Retinexformer"
HUGGINGFACE_REVISION = "69323474fda0a3448af63935f079570e69b91abb"
OFFICIAL_SOURCE_REVISION = "521b0bc8010cdc967fa920f2e71cc4d2aafb1f30"
PREPROCESSING_MODE = "RGB-float32-[0,1]-pad-bottom-right-to-multiple-of-4"

CHECKPOINT_SHA256 = {
    "SDSD_outdoor.pth": "19e6685dbc282fcbab83676d131f2f39f75aa14e815a64b29560ea47df18aae2",
    "NTIRE.pth": "ba460a6882090ff3312c11fe96b3e7dc5be8e013b8c3b3a7ef6a529cc5ff27fa",
}

CHECKPOINT_CONFIGS = {
    "SDSD_outdoor.pth": "Options/RetinexFormer_SDSD_outdoor.yml",
    "NTIRE.pth": "Options/RetinexFormer_NTIRE.yml",
}


@dataclass(frozen=True)
class EnhancementConfig:
    """Settings for the optional preprocessor; loading remains lazy."""

    enabled: bool = False
    checkpoint: Path = Path("models/retinexformer/SDSD_outdoor.pth")
    device: str = "cpu"
    preprocessing_mode: str = PREPROCESSING_MODE
    dark_luminance_threshold: float = 55.0

    def __post_init__(self) -> None:
        if not isinstance(self.enabled, bool):
            raise TypeError("enabled must be a boolean")
        if not isinstance(self.checkpoint, Path):
            object.__setattr__(self, "checkpoint", Path(self.checkpoint))
        threshold = self.dark_luminance_threshold
        if (
            isinstance(threshold, bool)
            or not isinstance(threshold, (int, float))
            or not math.isfinite(threshold)
            or not 0 <= threshold <= 255
        ):
            raise ValueError("dark_luminance_threshold must be finite and in [0, 255]")
        if not self.preprocessing_mode:
            raise ValueError("preprocessing_mode must not be empty")

    @classmethod
    def from_pipeline_config(cls, config: "PipelineConfig") -> "EnhancementConfig":
        model_config = config.models["retinexformer"]
        checkpoint = model_config.checkpoint or "models/retinexformer/SDSD_outdoor.pth"
        checkpoint_path = Path(checkpoint)
        if not checkpoint_path.is_absolute():
            checkpoint_path = config.project_root / checkpoint_path
        return cls(
            enabled=config.switches["use_retinexformer"],
            checkpoint=checkpoint_path,
        )

    @property
    def checkpoint_name(self) -> str:
        return self.checkpoint.name

    @property
    def expected_sha256(self) -> str | None:
        return CHECKPOINT_SHA256.get(self.checkpoint_name)

    @property
    def matching_config(self) -> str | None:
        return CHECKPOINT_CONFIGS.get(self.checkpoint_name)
