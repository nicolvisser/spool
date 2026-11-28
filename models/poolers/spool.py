from dataclasses import dataclass, field
from pathlib import Path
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
class SpoolPoolerConfig:
    wavlm: WavLMEncoderConfig = field(default_factory=WavLMEncoderConfig)
    output_layer: int = 22
    boundary_layer: int = 13
    win_size: int = 3
    prominence: float = 0.2

    def to_checkpoint(self) -> dict:
        """This info is added to the checkpoint to make sure we remember which layer was used for boundary detection."""
        return {"boundary_layer": self.boundary_layer}

    @property
    def required_wavlm_layers(self) -> int:
        return max(self.output_layer, self.boundary_layer)


@dataclass(frozen=True)
class SpoolPoolerOutput:
    segment_features: torch.Tensor
    segment_pad_mask: torch.Tensor
    segment_indices: torch.Tensor
    unpooled_features: torch.Tensor
    cos_smooth: torch.Tensor
    phasor: torch.Tensor


class SpoolPooler(nn.Module):
    def __init__(self, cfg: SpoolPoolerConfig | None = None) -> None:
        super().__init__()
        if cfg is None:
            cfg = SpoolPoolerConfig()
        self.cfg: SpoolPoolerConfig = cfg

        self.phasor_proj: nn.Linear = nn.Linear(cfg.wavlm.hidden_size, 2)

    @override
    def forward(
        self,
        all_hidden_states: list[torch.Tensor],
        seqlens: torch.Tensor,
    ):
        boundary_features = all_hidden_states[self.cfg.boundary_layer - 1]  # [B, T, D]
        unpooled_features = all_hidden_states[self.cfg.output_layer - 1]  # [B, T, D]

        phasor: torch.Tensor = self.phasor_proj(
            boundary_features.to(self.phasor_proj.weight.dtype)
        )

        boundaries_list, cos_smooth = extract_boundaries_from_phasor(
            phasor,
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

        return SpoolPoolerOutput(
            segment_features=segment_features,
            segment_pad_mask=segment_pad_mask,
            segment_indices=segment_indices,
            unpooled_features=unpooled_features,
            cos_smooth=cos_smooth,
            phasor=phasor,
        )

    @classmethod
    def from_pretrained(
        cls,
        checkpoint_path: str | Path,
        *,
        output_layer: int | None = None,
        win_size: int | None = None,
        prominence: float | None = None,
    ):
        """Load a pretrained SpoolPooler from a checkpoint.

        The checkpoint supplies the trained ``boundary_layer`` and
        ``phasor_proj`` weights. Inference knobs default to
        ``SpoolPoolerConfig`` values and may be overridden here.
        """
        checkpoint_path = Path(checkpoint_path)
        checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
        defaults = SpoolPoolerConfig()
        cfg = SpoolPoolerConfig(
            boundary_layer=checkpoint["cfg"]["boundary_layer"],
            output_layer=(
                defaults.output_layer if output_layer is None else output_layer
            ),
            win_size=defaults.win_size if win_size is None else win_size,
            prominence=defaults.prominence if prominence is None else prominence,
        )
        model = cls(cfg)
        model.load_state_dict(checkpoint["state_dict"])
        return model.eval()


def extract_boundaries_from_phasor(
    phasor: torch.Tensor,
    seqlens: torch.Tensor,
    window_size: int,
    prominence: float,
) -> tuple[list[torch.Tensor], torch.Tensor]:
    """Finds peak boundaries based on smoothed cosine signal of a predicted phasor."""
    device = phasor.device
    phasor = phasor.to(torch.float32)

    norms = torch.linalg.vector_norm(phasor, dim=-1)
    cos_signal = phasor[..., 0] / norms.clamp(min=1e-9)

    cos_smooth = box_smooth_1d(cos_signal, window_size, seqlens=seqlens)

    results = find_peaks(
        cos_smooth.detach(),
        prominence=prominence,
        seqlens=seqlens,
    )

    boundaries_list = []
    for (peaks_tensor, _), seqlen in zip(results, seqlens):
        upper_bounds = torch.cat([peaks_tensor, torch.tensor([seqlen], device=device)])
        boundaries_list.append(upper_bounds)

    return boundaries_list, cos_smooth
