"""Minimal usage example for all boundary/pooling systems and the OPT-125M LM."""

from pathlib import Path

import torch

from models import (
    FeatureQuantizer,
    FixedPooler,
    FixedPoolerConfig,
    SpoolPooler,
    TimestampPooler,
    WavLMEncoder,
    ZeroSylPooler,
    collapse_consecutive_sil_tensor,
    load_audio,
    load_opt_lm,
    load_timestamps_from_textgrid,
)

CHECKPOINTS_DIR = Path("checkpoints")
SAMPLE_AUDIO = Path("samples/sample.flac")
SAMPLE_TEXTGRID = Path("samples/sample.TextGrid")


def main() -> None:
    if not (CHECKPOINTS_DIR / "WavLM-Large.pt").is_file():
        raise FileNotFoundError(
            f"Missing checkpoints in {CHECKPOINTS_DIR.resolve()}. "
            "Download them from the GitHub release (see README.md)."
        )

    device = "cuda" if torch.cuda.is_available() else "cpu"

    # 1. Load 16 kHz mono audio and extract WavLM-Large features (up to layer 22).
    # WavLMEncoder.forward applies the exact paper preprocessing by default:
    # per-utterance LayerNorm -> right-pad to 320-sample hop -> center-pad (40, 40).
    wav = load_audio(SAMPLE_AUDIO).unsqueeze(0).unsqueeze(0).to(device)  # [1, 1, T]
    wavlm = WavLMEncoder.from_unilm_checkpoint(
        str(CHECKPOINTS_DIR / "WavLM-Large.pt"), num_layers=22
    ).to(device)

    with torch.inference_mode():
        encoded = wavlm(wav)

    def encode_units(pooler, quantizer, *extra_args) -> tuple[torch.Tensor, torch.Tensor]:
        with torch.inference_mode():
            pooled = pooler(encoded.all_hidden_states, encoded.seqlens, *extra_args)
            units = quantizer(pooled.segment_features, padding_mask=pooled.segment_pad_mask)
            units = units[~pooled.segment_pad_mask]
            collapsed = collapse_consecutive_sil_tensor(units, quantizer.sil_token_id)
        return units, collapsed

    # 2. ZeroSyl (unsupervised peak detection on layer-13 L2 norms)
    zerosyl_pooler = ZeroSylPooler().to(device)
    zerosyl_quant = FeatureQuantizer.from_pretrained(
        CHECKPOINTS_DIR / "quantizers/zerosyl-10k"
    ).to(device)
    zerosyl_units, zerosyl_collapsed = encode_units(zerosyl_pooler, zerosyl_quant)
    print(f"ZeroSyl ({len(zerosyl_units)} segs, SIL={zerosyl_quant.sil_token_id}):")
    print("  raw:      ", zerosyl_units.tolist())
    print("  collapsed:", zerosyl_collapsed.tolist())

    # 3. Spool (supervised linear phasor predictor on layer-13 features)
    spool_pooler = SpoolPooler.from_pretrained(
        CHECKPOINTS_DIR / "spool-syllables-boundary_layer-13.pt"
    ).to(device)
    spool_quant = FeatureQuantizer.from_pretrained(
        CHECKPOINTS_DIR / "quantizers/spool-syllables-10k"
    ).to(device)
    spool_units, spool_collapsed = encode_units(spool_pooler, spool_quant)
    print(f"\nSpool ({len(spool_units)} segs, SIL={spool_quant.sil_token_id}):")
    print("  raw:      ", spool_units.tolist())
    print("  collapsed:", spool_collapsed.tolist())

    # 4. MFA (oracle syllable timestamps from TextGrid)
    mfa_pooler = TimestampPooler().to(device)
    mfa_quant = FeatureQuantizer.from_pretrained(
        CHECKPOINTS_DIR / "quantizers/mfa-syllables-10k"
    ).to(device)
    syllable_starts = load_timestamps_from_textgrid(SAMPLE_TEXTGRID, "syllables")
    mfa_units, mfa_collapsed = encode_units(mfa_pooler, mfa_quant, [syllable_starts])
    print(f"\nMFA ({len(mfa_units)} segs, SIL={mfa_quant.sil_token_id}):")
    print("  raw:      ", mfa_units.tolist())
    print("  collapsed:", mfa_collapsed.tolist())

    # 5. Fixed 5 Hz (10-frame pooling -> 50 Hz / 10 = 5 Hz)
    fixed5_pooler = FixedPooler(FixedPoolerConfig(pool_size=10)).to(device)
    fixed5_quant = FeatureQuantizer.from_pretrained(
        CHECKPOINTS_DIR / "quantizers/fixed-5hz-10k"
    ).to(device)
    fixed5_units, fixed5_collapsed = encode_units(fixed5_pooler, fixed5_quant)
    print(f"\nFixed 5 Hz ({len(fixed5_units)} segs, SIL={fixed5_quant.sil_token_id}):")
    print("  raw:      ", fixed5_units.tolist())
    print("  collapsed:", fixed5_collapsed.tolist())

    # 6. Fixed 10 Hz (5-frame pooling -> 50 Hz / 5 = 10 Hz)
    fixed10_pooler = FixedPooler(FixedPoolerConfig(pool_size=5)).to(device)
    fixed10_quant = FeatureQuantizer.from_pretrained(
        CHECKPOINTS_DIR / "quantizers/fixed-10hz-10k"
    ).to(device)
    fixed10_units, fixed10_collapsed = encode_units(fixed10_pooler, fixed10_quant)
    print(f"\nFixed 10 Hz ({len(fixed10_units)} segs, SIL={fixed10_quant.sil_token_id}):")
    print("  raw:      ", fixed10_units.tolist())
    print("  collapsed:", fixed10_collapsed.tolist())

    # 7. Spoken Language Model (OPT-125M) forward pass on ZeroSyl units
    lm = load_opt_lm(CHECKPOINTS_DIR / "opt125m/zerosyl-10k/zerosyl-10k.pt").to(device)
    bos = torch.tensor([[lm.config.bos_token_id]], dtype=torch.long, device=device)
    input_ids = torch.cat([bos, zerosyl_collapsed.unsqueeze(0)], dim=1)
    with torch.inference_mode():
        logits = lm(input_ids).logits  # [1, 1 + len(zerosyl_collapsed), vocab_size]

    print(f"\nOPT-125M (ZeroSyl) logits shape: {tuple(logits.shape)}")
    print("  first-step logits[:5]:", [round(x, 4) for x in logits[0, 0, :5].tolist()])
    top_ids = logits[0, -1].topk(5).indices.tolist()
    print("  next-unit top-5 after utterance:", top_ids)


if __name__ == "__main__":
    main()
