"""Audio constants and ZeroSyl-style waveform preprocessing."""

import torch
import torch.nn.functional as F

# WavLM-Large CNN receptive field / hop (matches ``WavLMEncoderConfig``).
DEFAULT_SAMPLE_RATE = 16_000
WAVLM_CONV_HOP = 320
WAVLM_CENTER_PAD = (400 - 320) // 2  # 40
WAVLM_FRAME_RATE = DEFAULT_SAMPLE_RATE / WAVLM_CONV_HOP  # 50 Hz at 16 kHz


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
