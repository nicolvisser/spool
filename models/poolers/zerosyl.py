from dataclasses import dataclass, field
from typing import override

import torch
import torch.nn as nn

from ..peaks import find_peaks
from ..wavlm import WavLMEncoderConfig
from .common import (
    box_smooth_1d,
    build_segment_indices,
    build_segment_pad_mask,
    meanpool,
)


@dataclass(frozen=True)
class ZeroSylPoolerConfig:
    wavlm: WavLMEncoderConfig = field(default_factory=WavLMEncoderConfig)
    output_layer: int = 22
    boundary_layer: int = 13
    win_size: int = 3
    prominence: float = 0.45

    @property
    def required_wavlm_layers(self) -> int:
        return max(self.output_layer, self.boundary_layer)


@dataclass(frozen=True)
class ZeroSylPoolerOutput:
    segment_features: torch.Tensor
    segment_pad_mask: torch.Tensor
    segment_indices: torch.Tensor
    unpooled_features: torch.Tensor
    norms_smooth: torch.Tensor


class ZeroSylPooler(nn.Module):
    def __init__(self, cfg: ZeroSylPoolerConfig | None = None) -> None:
        super().__init__()
        if cfg is None:
            cfg = ZeroSylPoolerConfig()
        self.cfg: ZeroSylPoolerConfig = cfg

    @override
    def forward(
        self,
        all_hidden_states: list[torch.Tensor],
        seqlens: torch.Tensor,
    ):
        boundary_features = all_hidden_states[self.cfg.boundary_layer - 1]  # [B, T, D]
        unpooled_features = all_hidden_states[self.cfg.output_layer - 1]  # [B, T, D]

        boundaries_list, norms_smooth = extract_boundaries_from_norms(
            boundary_features,
            seqlens=seqlens,
            window_size=self.cfg.win_size,
            prominence=self.cfg.prominence,
        )

        segment_indices = build_segment_indices(
            boundaries_list=boundaries_list,
            seqlens=seqlens,
            max_seqlen=boundary_features.size(1),
            device=boundary_features.device,
        )
        segment_pad_mask = build_segment_pad_mask(segment_indices)
        segment_features = meanpool(unpooled_features, segment_indices)

        return ZeroSylPoolerOutput(
            segment_features=segment_features,
            segment_pad_mask=segment_pad_mask,
            segment_indices=segment_indices,
            unpooled_features=unpooled_features,
            norms_smooth=norms_smooth,
        )


def extract_boundaries_from_norms(
    boundary_features: torch.Tensor,
    seqlens: torch.Tensor,
    window_size: int,
    prominence: float,
) -> tuple[list[torch.Tensor], torch.Tensor]:

    device = boundary_features.device
    boundary_features = boundary_features.to(torch.float32)

    norms = torch.linalg.vector_norm(boundary_features, dim=-1)

    # Standardize over valid frames only; padded frames would otherwise
    # shift the mean/std relative to single-item inference.
    # When doing unbatched/unpadded inference, this is equivalent to
    # norms = (norms - norms.mean()) / (norms.std() + 1e-9)
    positions = torch.arange(norms.size(1), device=device)
    valid = (positions.unsqueeze(0) < seqlens.unsqueeze(1)).to(norms.dtype)
    counts = seqlens.unsqueeze(1).to(norms.dtype)
    mean = (norms * valid).sum(dim=-1, keepdim=True) / counts
    var = ((norms - mean).pow(2) * valid).sum(dim=-1, keepdim=True) / counts
    norms = (norms - mean) / (var.sqrt() + 1e-9)

    norms_smooth = box_smooth_1d(norms, window_size, seqlens=seqlens)

    results = find_peaks(
        norms_smooth.detach(),
        prominence=prominence,
        seqlens=seqlens,
    )

    boundaries_list = []
    for (peaks_tensor, _), seqlen in zip(results, seqlens):
        upper_bounds = torch.cat([peaks_tensor, torch.tensor([seqlen], device=device)])
        boundaries_list.append(upper_bounds)

    return boundaries_list, norms_smooth
