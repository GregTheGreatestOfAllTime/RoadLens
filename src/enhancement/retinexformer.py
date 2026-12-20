"""Lazy Retinexformer inference using the official checkpoint architecture.

The architecture is adapted from:
https://github.com/caiyuanhao1998/Retinexformer
Copyright (c) 2023 Yuanhao Cai. See docs/retinexformer.md for the MIT notice.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass
import hashlib
from pathlib import Path
from threading import Lock
from time import perf_counter
from typing import Literal
import warnings

import numpy as np
import torch
from torch import Tensor, nn
import torch.nn.functional as F

from .config import EnhancementConfig, PREPROCESSING_MODE


ColorOrder = Literal["BGR", "RGB"]


@dataclass(frozen=True)
class EnhancementMetadata:
    checkpoint: str
    preprocessing_mode: str
    applied: bool
    reason: str
    elapsed_seconds: float
    visibility: str | None = None
    error: str | None = None


@dataclass(frozen=True)
class EnhancementResult:
    image: np.ndarray | str | Path
    metadata: EnhancementMetadata


class _GELU(nn.Module):
    def forward(self, image: Tensor) -> Tensor:
        return F.gelu(image)


class _PreNorm(nn.Module):
    def __init__(self, dim: int, layer: nn.Module) -> None:
        super().__init__()
        self.fn = layer
        self.norm = nn.LayerNorm(dim)

    def forward(self, image: Tensor) -> Tensor:
        return self.fn(self.norm(image))


class _IlluminationEstimator(nn.Module):
    def __init__(self, n_features: int, input_features: int = 4, output_features: int = 3):
        super().__init__()
        self.conv1 = nn.Conv2d(input_features, n_features, kernel_size=1, bias=True)
        self.depth_conv = nn.Conv2d(
            n_features, n_features, kernel_size=5, padding=2, bias=True,
            groups=input_features,
        )
        self.conv2 = nn.Conv2d(n_features, output_features, kernel_size=1, bias=True)

    def forward(self, image: Tensor) -> tuple[Tensor, Tensor]:
        mean = image.mean(dim=1, keepdim=True)
        features = self.depth_conv(self.conv1(torch.cat([image, mean], dim=1)))
        return features, self.conv2(features)


class _IlluminationGuidedAttention(nn.Module):
    def __init__(self, dim: int, dim_head: int, heads: int) -> None:
        super().__init__()
        self.num_heads = heads
        self.dim_head = dim_head
        self.to_q = nn.Linear(dim, dim_head * heads, bias=False)
        self.to_k = nn.Linear(dim, dim_head * heads, bias=False)
        self.to_v = nn.Linear(dim, dim_head * heads, bias=False)
        self.rescale = nn.Parameter(torch.ones(heads, 1, 1))
        self.proj = nn.Linear(dim_head * heads, dim, bias=True)
        self.pos_emb = nn.Sequential(
            nn.Conv2d(dim, dim, 3, 1, 1, bias=False, groups=dim),
            _GELU(),
            nn.Conv2d(dim, dim, 3, 1, 1, bias=False, groups=dim),
        )
        self.dim = dim

    def forward(self, features: Tensor, illumination: Tensor) -> Tensor:
        batch, height, width, channels = features.shape
        tokens = height * width

        def split_heads(value: Tensor) -> Tensor:
            return value.reshape(
                batch, tokens, self.num_heads, self.dim_head
            ).permute(0, 2, 1, 3)

        flat = features.reshape(batch, tokens, channels)
        q = split_heads(self.to_q(flat))
        k = split_heads(self.to_k(flat))
        projected_v = self.to_v(flat)
        v = split_heads(projected_v)
        illumination = split_heads(illumination.reshape(batch, tokens, channels))
        v = v * illumination

        q = F.normalize(q.transpose(-2, -1), dim=-1, p=2)
        k = F.normalize(k.transpose(-2, -1), dim=-1, p=2)
        v = v.transpose(-2, -1)
        attention = ((k @ q.transpose(-2, -1)) * self.rescale).softmax(dim=-1)
        attended = attention @ v
        attended = attended.permute(0, 3, 1, 2).reshape(
            batch, tokens, self.num_heads * self.dim_head
        )
        output = self.proj(attended).view(batch, height, width, channels)
        position = self.pos_emb(
            projected_v.reshape(batch, height, width, channels).permute(0, 3, 1, 2)
        ).permute(0, 2, 3, 1)
        return output + position


class _FeedForward(nn.Module):
    def __init__(self, dim: int, mult: int = 4) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(dim, dim * mult, 1, 1, bias=False),
            _GELU(),
            nn.Conv2d(dim * mult, dim * mult, 3, 1, 1, bias=False, groups=dim * mult),
            _GELU(),
            nn.Conv2d(dim * mult, dim, 1, 1, bias=False),
        )

    def forward(self, features: Tensor) -> Tensor:
        output = self.net(features.permute(0, 3, 1, 2).contiguous())
        return output.permute(0, 2, 3, 1)


class _IlluminationGuidedAttentionBlock(nn.Module):
    def __init__(self, dim: int, dim_head: int, heads: int, num_blocks: int) -> None:
        super().__init__()
        self.blocks = nn.ModuleList([
            nn.ModuleList([
                _IlluminationGuidedAttention(dim, dim_head, heads),
                _PreNorm(dim, _FeedForward(dim)),
            ])
            for _ in range(num_blocks)
        ])

    def forward(self, features: Tensor, illumination: Tensor) -> Tensor:
        features = features.permute(0, 2, 3, 1)
        illumination = illumination.permute(0, 2, 3, 1)
        for attention, feed_forward in self.blocks:
            features = attention(features, illumination) + features
            features = feed_forward(features) + features
        return features.permute(0, 3, 1, 2)


class _Denoiser(nn.Module):
    def __init__(
        self, in_dim: int = 3, out_dim: int = 3, dim: int = 31,
        level: int = 2, num_blocks: tuple[int, ...] = (2, 4, 4),
    ) -> None:
        super().__init__()
        self.dim = dim
        self.level = level
        self.embedding = nn.Conv2d(in_dim, dim, 3, 1, 1, bias=False)

        self.encoder_layers = nn.ModuleList()
        dim_level = dim
        for index in range(level):
            self.encoder_layers.append(nn.ModuleList([
                _IlluminationGuidedAttentionBlock(
                    dim_level, dim_head=dim, heads=dim_level // dim,
                    num_blocks=num_blocks[index],
                ),
                nn.Conv2d(dim_level, dim_level * 2, 4, 2, 1, bias=False),
                nn.Conv2d(dim_level, dim_level * 2, 4, 2, 1, bias=False),
            ]))
            dim_level *= 2

        self.bottleneck = _IlluminationGuidedAttentionBlock(
            dim_level, dim_head=dim, heads=dim_level // dim,
            num_blocks=num_blocks[-1],
        )
        self.decoder_layers = nn.ModuleList()
        for index in range(level):
            self.decoder_layers.append(nn.ModuleList([
                nn.ConvTranspose2d(
                    dim_level, dim_level // 2, stride=2, kernel_size=2,
                    padding=0, output_padding=0,
                ),
                nn.Conv2d(dim_level, dim_level // 2, 1, 1, bias=False),
                _IlluminationGuidedAttentionBlock(
                    dim_level // 2, dim_head=dim,
                    heads=(dim_level // 2) // dim,
                    num_blocks=num_blocks[level - 1 - index],
                ),
            ]))
            dim_level //= 2

        self.mapping = nn.Conv2d(dim, out_dim, 3, 1, 1, bias=False)
        self.lrelu = nn.LeakyReLU(negative_slope=0.1, inplace=True)

    def forward(self, image: Tensor, illumination: Tensor) -> Tensor:
        features = self.embedding(image)
        encoder_features = []
        illumination_features = []
        for block, downsample, illumination_downsample in self.encoder_layers:
            features = block(features, illumination)
            illumination_features.append(illumination)
            encoder_features.append(features)
            features = downsample(features)
            illumination = illumination_downsample(illumination)

        features = self.bottleneck(features, illumination)
        for index, (upsample, fusion, block) in enumerate(self.decoder_layers):
            features = upsample(features)
            features = fusion(torch.cat(
                [features, encoder_features[self.level - 1 - index]], dim=1
            ))
            illumination = illumination_features[self.level - 1 - index]
            features = block(features, illumination)
        return self.mapping(features) + image


class _RetinexformerSingleStage(nn.Module):
    def __init__(
        self,
        in_channels: int = 3,
        out_channels: int = 3,
        n_feat: int = 31,
        num_blocks: tuple[int, ...] = (1, 1, 1),
    ) -> None:
        super().__init__()
        self.estimator = _IlluminationEstimator(n_feat)
        self.denoiser = _Denoiser(
            in_dim=in_channels, out_dim=out_channels, dim=n_feat,
            level=2, num_blocks=num_blocks,
        )

    def forward(self, image: Tensor) -> Tensor:
        illumination_features, illumination_map = self.estimator(image)
        input_image = image * illumination_map + image
        return self.denoiser(input_image, illumination_features)


class _Retinexformer(nn.Module):
    def __init__(
        self,
        in_channels: int = 3,
        out_channels: int = 3,
        n_feat: int = 31,
        stage: int = 3,
        num_blocks: tuple[int, ...] = (1, 1, 1),
    ) -> None:
        super().__init__()
        self.stage = stage
        self.body = nn.Sequential(*[
            _RetinexformerSingleStage(
                in_channels=in_channels,
                out_channels=out_channels,
                n_feat=n_feat,
                num_blocks=num_blocks,
            )
            for _ in range(stage)
        ])

    def forward(self, image: Tensor) -> Tensor:
        return self.body(image)


ModelFactory = Callable[[], nn.Module]


class RetinexformerEnhancer:
    """Run official Retinexformer weights on one uint8 BGR/RGB frame."""

    def __init__(
        self,
        config: EnhancementConfig,
        *,
        model_factory: ModelFactory | None = None,
    ) -> None:
        self.config = config
        self._model_factory = model_factory or self._create_model
        self._model: nn.Module | None = None
        self._device: torch.device | None = None
        self._load_lock = Lock()

    def _create_model(self) -> nn.Module:
        return _Retinexformer(
            in_channels=3,
            out_channels=3,
            n_feat=40,
            stage=1,
            num_blocks=(1, 2, 2),
        )

    def _load_model(self) -> tuple[nn.Module, torch.device]:
        with self._load_lock:
            if self._model is not None and self._device is not None:
                return self._model, self._device
            checkpoint_path = self.config.checkpoint
            if not checkpoint_path.is_file():
                raise FileNotFoundError(
                    f"Retinexformer checkpoint does not exist: {checkpoint_path}"
                )
            expected_hash = self.config.expected_sha256
            if expected_hash is not None:
                digest = hashlib.sha256()
                with checkpoint_path.open("rb") as stream:
                    for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                        digest.update(chunk)
                if digest.hexdigest() != expected_hash:
                    raise ValueError(
                        f"Unexpected SHA-256 for {checkpoint_path.name}: "
                        f"{digest.hexdigest()}"
                    )

            checkpoint = torch.load(
                checkpoint_path, map_location="cpu", weights_only=True
            )
            if not isinstance(checkpoint, Mapping):
                raise TypeError("Expected a state-dictionary checkpoint.")
            state = checkpoint.get("params_ema", checkpoint.get("params", checkpoint))
            if not isinstance(state, Mapping):
                raise TypeError("Checkpoint does not contain a state dictionary.")
            state = {
                key.removeprefix("module."): value for key, value in state.items()
            }
            model = self._model_factory()
            model.load_state_dict(state, strict=True)

            device_name = self.config.device
            device = torch.device(device_name)
            if device.type not in {"cpu", "cuda"}:
                raise ValueError("Retinexformer device must be cpu or cuda[:index].")
            if device.type == "cuda":
                if not torch.cuda.is_available():
                    raise ValueError("CUDA was requested but is unavailable.")
                if device.index is not None and device.index >= torch.cuda.device_count():
                    raise ValueError(f"CUDA device {device.index} does not exist.")
            model = model.eval().to(device)
            self._model, self._device = model, device
            return model, device

    @staticmethod
    def _as_tensor(image: np.ndarray, color_order: ColorOrder) -> tuple[Tensor, bool]:
        if not isinstance(image, np.ndarray) or image.ndim != 3 or image.shape[2] != 3:
            raise ValueError("Image must be an HxWx3 NumPy array.")
        if image.shape[0] == 0 or image.shape[1] == 0:
            raise ValueError("Image dimensions must be non-zero.")
        if image.dtype == np.uint8:
            normalized = image.astype(np.float32) / 255.0
            is_uint8 = True
        elif np.issubdtype(image.dtype, np.floating):
            normalized = image.astype(np.float32)
            if not np.isfinite(normalized).all() or np.any(
                (normalized < 0) | (normalized > 1)
            ):
                raise ValueError("Floating-point images must contain finite values in [0, 1].")
            is_uint8 = False
        else:
            raise TypeError("Image dtype must be uint8 or a floating-point type.")
        if color_order == "BGR":
            normalized = normalized[:, :, ::-1]
        elif color_order != "RGB":
            raise ValueError("color_order must be 'BGR' or 'RGB'.")
        tensor = torch.from_numpy(np.ascontiguousarray(normalized))
        return tensor.permute(2, 0, 1).unsqueeze(0), is_uint8

    @torch.inference_mode()
    def enhance(
        self, image: np.ndarray, *, color_order: ColorOrder = "BGR"
    ) -> np.ndarray:
        """Return same-size pixels in the input channel order and value range."""
        tensor, is_uint8 = self._as_tensor(image, color_order)
        height, width = tensor.shape[-2:]
        pad_h, pad_w = (-height) % 4, (-width) % 4
        if pad_h or pad_w:
            mode = "reflect" if height > pad_h and width > pad_w else "replicate"
            tensor = F.pad(tensor, (0, pad_w, 0, pad_h), mode=mode)

        model, device = self._load_model()
        output = model(tensor.to(device))
        if not isinstance(output, Tensor) or output.ndim != 4 or output.shape[:2] != (1, 3):
            raise ValueError("Retinexformer returned an invalid image tensor.")
        output = output[..., :height, :width].clamp(0, 1)[0]
        array = output.permute(1, 2, 0).cpu().numpy()
        if color_order == "BGR":
            array = array[:, :, ::-1]
        if is_uint8:
            return np.rint(array * 255).astype(np.uint8)
        return array.astype(image.dtype, copy=False)


def failed_enhancement_result(
    image: np.ndarray | str | Path,
    config: EnhancementConfig,
    error: Exception,
    *,
    visibility: str | None,
    started_at: float,
) -> EnhancementResult:
    message = f"{type(error).__name__}: {error}"
    warnings.warn(
        f"Retinexformer failed for {config.checkpoint_name}; using original image. "
        f"{message}",
        RuntimeWarning,
        stacklevel=2,
    )
    return EnhancementResult(
        image=image,
        metadata=EnhancementMetadata(
            checkpoint=config.checkpoint_name,
            preprocessing_mode=config.preprocessing_mode or PREPROCESSING_MODE,
            applied=False,
            reason="enhancement_failed",
            elapsed_seconds=perf_counter() - started_at,
            visibility=visibility,
            error=message,
        ),
    )
