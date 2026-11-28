import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import override

import torch
import torch.nn as nn

from ..audio import DEFAULT_SAMPLE_RATE
from ..wavlm import WavLMEncoderConfig
from .common import build_segment_indices, build_segment_pad_mask, meanpool


def load_timestamps_from_textgrid(path: str | Path, tier_name: str) -> torch.Tensor:
    try:
        import tgt

        textgrid = tgt.read_textgrid(str(path), include_empty_intervals=True)
        tier = textgrid.get_tier_by_name(tier_name)
        starts = [interval.start_time for interval in tier]
        return torch.tensor(starts, dtype=torch.float32)
    except ImportError:
        text = Path(path).read_text(encoding="utf-8")
        pattern = re.compile(
            rf'name = "{re.escape(tier_name)}".*?intervals: size = \d+(.*?)(?=\n\s*item \[|\Z)',
            re.DOTALL,
        )
        match = pattern.search(text)
        if not match:
            raise ValueError(f"Tier {tier_name!r} not found in {path}")
        starts = [float(x) for x in re.findall(r"xmin = ([\d.eE+-]+)", match.group(1))]
        return torch.tensor(starts, dtype=torch.float32)


@dataclass(frozen=True)
class TimestampPoolerConfig:
    wavlm: WavLMEncoderConfig = field(default_factory=WavLMEncoderConfig)
    output_layer: int = 22
    sample_rate: int = DEFAULT_SAMPLE_RATE

    @property
    def required_wavlm_layers(self) -> int:
        return self.output_layer


@dataclass(frozen=True)
class TimestampPoolerOuput:
    segment_features: torch.Tensor
    segment_pad_mask: torch.Tensor
    segment_indices: torch.Tensor
    unpooled_features: torch.Tensor


class TimestampPooler(nn.Module):
    def __init__(self, cfg: TimestampPoolerConfig | None = None) -> None:
        super().__init__()
        if cfg is None:
            cfg = TimestampPoolerConfig()
        self.cfg: TimestampPoolerConfig = cfg

    @override
    def forward(
        self,
        all_hidden_states: list[torch.Tensor],
        seqlens: torch.Tensor,
        user_timestamps: list[torch.Tensor],
    ):
        unpooled_features = all_hidden_states[self.cfg.output_layer - 1]

        device = unpooled_features.device
        _, max_T, _ = unpooled_features.shape

        boundaries_list = extract_boundaries_from_timestamps(
            user_timestamps,
            seqlens,
            self.cfg.sample_rate,
            self.cfg.wavlm.conv_hop_length,
            device,
        )

        segment_indices = build_segment_indices(boundaries_list, seqlens, max_T, device)
        segment_pad_mask = build_segment_pad_mask(segment_indices)
        segment_features = meanpool(unpooled_features, segment_indices)

        return TimestampPoolerOuput(
            segment_features=segment_features,
            segment_pad_mask=segment_pad_mask,
            segment_indices=segment_indices,
            unpooled_features=unpooled_features,
        )


def extract_boundaries_from_timestamps(
    user_timestamps: list[torch.Tensor],
    seqlens: torch.Tensor,
    sample_rate: int,
    hop_length: int,
    device: torch.device,
) -> list[torch.Tensor]:
    """Converts user timestamps into frame boundaries."""
    factor = sample_rate / hop_length
    boundaries_list = []

    for b, ts in enumerate(user_timestamps):
        frames = torch.round(ts.to(device) * factor).long()
        frames = torch.cat([frames, torch.tensor([seqlens[b]], device=device)])
        frames = torch.clamp(frames, min=0, max=seqlens[b])
        frames = torch.unique_consecutive(frames)
        boundaries_list.append(frames)

    return boundaries_list
