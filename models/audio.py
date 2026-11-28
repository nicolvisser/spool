"""Audio loading and ZeroSyl-style waveform preprocessing."""

from math import gcd
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

# WavLM-Large CNN receptive field / hop (matches ``WavLMEncoderConfig``).
DEFAULT_SAMPLE_RATE = 16_000
WAVLM_CONV_HOP = 320
WAVLM_CENTER_PAD = (400 - 320) // 2  # 40
WAVLM_FRAME_RATE = DEFAULT_SAMPLE_RATE / WAVLM_CONV_HOP  # 50 Hz at 16 kHz


def load_audio(
    path: str | Path,
    sample_rate: int = DEFAULT_SAMPLE_RATE,
) -> torch.Tensor:
    """Load an audio file as a 1D float32 mono tensor at ``sample_rate`` Hz."""
    try:
        import soundfile as sf

        audio, sr = sf.read(str(path), dtype="float32", always_2d=False)
        if audio.ndim == 2:
            audio = audio.mean(axis=1, dtype=np.float32)
    except ImportError:
        import torchaudio

        wav, sr = torchaudio.load(str(path))
        audio = wav.mean(dim=0).numpy().astype(np.float32, copy=False)

    if sr != sample_rate:
        from scipy.signal import resample_poly

        factor = gcd(sr, sample_rate)
        audio = resample_poly(audio, sample_rate // factor, sr // factor).astype(
            np.float32, copy=False
        )
    return torch.from_numpy(np.ascontiguousarray(audio, dtype=np.float32))


def preprocess_wav(
    wav_1d: torch.Tensor,
    *,
    hop: int = WAVLM_CONV_HOP,
    center_pad: int = WAVLM_CENTER_PAD,
) -> tuple[torch.Tensor, int]:
    """Per-utterance LayerNorm -> right-pad-to-hop -> center-pad.

    Args:
        wav_1d: Mono waveform ``[T]`` (or ``[1, T]``).

    Returns:
        Preprocessed mono waveform ``[T']`` and its sample length ``T'``.
        Feature length is ``(T' - 2 * center_pad) // hop``.
    """
    if wav_1d.ndim == 2:
        assert wav_1d.size(0) == 1, (
            f"Expected mono [1, T] or [T], got {tuple(wav_1d.shape)}"
        )
        wav_1d = wav_1d.squeeze(0)
    assert wav_1d.ndim == 1, f"Expected mono waveform, got shape {tuple(wav_1d.shape)}"

    wav = F.layer_norm(wav_1d.unsqueeze(0), wav_1d.unsqueeze(0).shape).squeeze(0)
    pad = hop - (wav.size(0) % hop)
    wav = F.pad(wav, (0, pad))
    wav = F.pad(wav, (center_pad, center_pad))
    return wav, int(wav.size(0))
