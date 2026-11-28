from dataclasses import dataclass, field
from typing import override

import torch
import torch.nn as nn

from ..wavlm import WavLMEncoderConfig


@dataclass(frozen=True)
class FixedPoolerConfig:
    wavlm: WavLMEncoderConfig = field(default_factory=WavLMEncoderConfig)
    output_layer: int = 22
    pool_size: int = 10

    @property
    def required_wavlm_layers(self) -> int:
        return self.output_layer


@dataclass(frozen=True)
class FixedPoolerOutput:
    segment_features: torch.Tensor
    segment_pad_mask: torch.Tensor
    segment_indices: torch.Tensor
    unpooled_features: torch.Tensor


class FixedPooler(nn.Module):
    def __init__(self, cfg: FixedPoolerConfig | None = None) -> None:
        super().__init__()
        if cfg is None:
            cfg = FixedPoolerConfig()
        self.cfg: FixedPoolerConfig = cfg

    @override
    def forward(
        self,
        all_hidden_states: list[torch.Tensor],
        seqlens: torch.Tensor,
    ):
        unpooled_features = all_hidden_states[self.cfg.output_layer - 1]

        _, T, _ = unpooled_features.shape
        P = self.cfg.pool_size

        positions = torch.arange(T, device=seqlens.device)
        key_padding_mask = positions.unsqueeze(0) >= seqlens.unsqueeze(1)
        valid_mask = (~key_padding_mask).unsqueeze(-1).to(unpooled_features.dtype)

        masked_features = unpooled_features * valid_mask

        # Floor pooling: drop the incomplete final window (T % pool_size frames).
        pooled_features_T = torch.nn.functional.avg_pool1d(
            masked_features.transpose(1, 2), kernel_size=P, stride=P, ceil_mode=False
        )  # [B, D, N]
        pooled_mask_T = torch.nn.functional.avg_pool1d(
            valid_mask.transpose(1, 2), kernel_size=P, stride=P, ceil_mode=False
        )  # [B, 1, N]

        segment_features = (
            pooled_features_T / pooled_mask_T.clamp(min=1e-7)
        ).transpose(1, 2)

        # Only keep complete windows that lie fully inside each utterance.
        num_segments = seqlens // P
        n_pooled = segment_features.shape[1]
        segment_pad_mask = torch.arange(n_pooled, device=seqlens.device).unsqueeze(
            0
        ) >= num_segments.unsqueeze(1)
        segment_features = segment_features * (~segment_pad_mask).unsqueeze(-1).to(
            segment_features.dtype
        )

        # Remainder frames (and batch padding) are not assigned to any segment.
        max_covered = num_segments * P
        uncovered = positions.unsqueeze(0) >= max_covered.unsqueeze(1)
        segment_indices = torch.where(uncovered, -1, positions // P)

        return FixedPoolerOutput(
            segment_features=segment_features,
            segment_pad_mask=segment_pad_mask,
            segment_indices=segment_indices,
            unpooled_features=unpooled_features,
        )
