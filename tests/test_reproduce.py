"""Verify bit-for-bit reproduction between spool/, parent spoolers/, and ONNX exports."""

from pathlib import Path
import sys

import numpy as np
import pytest
import torch
from torchcodec.decoders import AudioDecoder

SPOOL_ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = SPOOL_ROOT.parent
CHECKPOINTS = SPOOL_ROOT / "checkpoints"
SAMPLES = SPOOL_ROOT / "samples"
WEIGHTS = SPOOL_ROOT / "demo" / "weights"

if str(SPOOL_ROOT) not in sys.path:
    sys.path.insert(0, str(SPOOL_ROOT))

from models import (  # noqa: E402
    FeatureQuantizer,
    FixedPooler,
    FixedPoolerConfig,
    SpoolPooler,
    TimestampPooler,
    WavLMEncoder,
    ZeroSylPooler,
    collapse_consecutive_sil_tensor,
    load_opt_lm,
    load_timestamps_from_textgrid,
    preprocess_wav,
)


def _has_checkpoints() -> bool:
    return (CHECKPOINTS / "WavLM-Large.pt").is_file()


def _has_onnx_weights() -> bool:
    return (WEIGHTS / "onnx-manifest.json").is_file()


@pytest.mark.skipif(not _has_checkpoints(), reason="checkpoints not present")
def test_pytorch_reproduces_parent_repo() -> None:
    if str(REPO_ROOT) not in sys.path:
        sys.path.insert(0, str(REPO_ROOT))

    from spoolers.models.poolers import (
        FixedPooler as ParentFixedPooler,
        FixedPoolerConfig as ParentFixedPoolerConfig,
        SpoolPooler as ParentSpoolPooler,
        TimestampPooler as ParentTimestampPooler,
        ZeroSylPooler as ParentZeroSylPooler,
    )
    from spoolers.models.poolers.timestamp import (
        load_timestamps_from_textgrid as parent_load_ts,
    )
    from spoolers.models.quantizer import FeatureQuantizer as ParentFeatureQuantizer
    from spoolers.models.wavlm import WavLMEncoder as ParentWavLMEncoder
    from spoolers.tokens import (
        collapse_consecutive_sil_tensor as parent_collapse,
    )

    sample_path = SAMPLES / "sample.flac"
    tg_path = SAMPLES / "sample.TextGrid"

    wav_new = (
        AudioDecoder(sample_path, sample_rate=16_000, num_channels=1)
        .get_all_samples()
        .data
    )
    prep_new, len_new = preprocess_wav(wav_new)
    assert len_new == len(prep_new)

    wav_batch = wav_new.unsqueeze(0)
    enc_new = WavLMEncoder.from_unilm_checkpoint(
        str(CHECKPOINTS / "WavLM-Large.pt"), num_layers=22
    )
    enc_ref = ParentWavLMEncoder.from_unilm_checkpoint(
        str(CHECKPOINTS / "WavLM-Large.pt"), num_layers=22
    )
    with torch.inference_mode():
        out_new = enc_new(wav_batch)
        out_ref = enc_ref(wav_batch)
    assert torch.equal(out_new.seqlens, out_ref.seqlens)
    assert torch.equal(out_new.all_hidden_states[12], out_ref.all_hidden_states[12])
    assert torch.equal(out_new.all_hidden_states[21], out_ref.all_hidden_states[21])

    with torch.inference_mode():
        zs_new = ZeroSylPooler()(out_new.all_hidden_states, out_new.seqlens)
        zs_ref = ParentZeroSylPooler()(out_ref.all_hidden_states, out_ref.seqlens)
        assert torch.equal(zs_new.norms_smooth, zs_ref.norms_smooth)
        assert torch.equal(zs_new.segment_indices, zs_ref.segment_indices)
        assert torch.equal(zs_new.segment_features, zs_ref.segment_features)

        q_zs_new = FeatureQuantizer.from_pretrained(
            CHECKPOINTS / "quantizers/zerosyl-10k"
        )
        q_zs_ref = ParentFeatureQuantizer.from_pretrained(
            CHECKPOINTS / "quantizers/zerosyl-10k"
        )
        u_zs_new = q_zs_new(zs_new.segment_features, zs_new.segment_pad_mask)
        u_zs_ref = q_zs_ref(zs_ref.segment_features, zs_ref.segment_pad_mask)
        assert torch.equal(u_zs_new, u_zs_ref)

    spool_ckpt = CHECKPOINTS / "spool-syllables-boundary_layer-13.pt"
    with torch.inference_mode():
        sp_new = SpoolPooler.from_pretrained(spool_ckpt)(
            out_new.all_hidden_states, out_new.seqlens
        )
        sp_ref = ParentSpoolPooler.from_pretrained(spool_ckpt)(
            out_ref.all_hidden_states, out_ref.seqlens
        )
        assert torch.equal(sp_new.phasor, sp_ref.phasor)
        assert torch.equal(sp_new.cos_smooth, sp_ref.cos_smooth)
        assert torch.equal(sp_new.segment_indices, sp_ref.segment_indices)
        assert torch.equal(sp_new.segment_features, sp_ref.segment_features)

        q_sp_new = FeatureQuantizer.from_pretrained(
            CHECKPOINTS / "quantizers/spool-syllables-10k"
        )
        q_sp_ref = ParentFeatureQuantizer.from_pretrained(
            CHECKPOINTS / "quantizers/spool-syllables-10k"
        )
        assert torch.equal(
            q_sp_new(sp_new.segment_features, sp_new.segment_pad_mask),
            q_sp_ref(sp_ref.segment_features, sp_ref.segment_pad_mask),
        )

    ts_new = load_timestamps_from_textgrid(tg_path, "syllables")
    ts_ref = parent_load_ts(tg_path, "syllables")
    assert torch.equal(ts_new, ts_ref)
    with torch.inference_mode():
        mfa_new = TimestampPooler()(
            out_new.all_hidden_states, out_new.seqlens, [ts_new]
        )
        mfa_ref = ParentTimestampPooler()(
            out_ref.all_hidden_states, out_ref.seqlens, [ts_ref]
        )
        assert torch.equal(mfa_new.segment_indices, mfa_ref.segment_indices)
        assert torch.equal(mfa_new.segment_features, mfa_ref.segment_features)

        q_mfa_new = FeatureQuantizer.from_pretrained(
            CHECKPOINTS / "quantizers/mfa-syllables-10k"
        )
        q_mfa_ref = ParentFeatureQuantizer.from_pretrained(
            CHECKPOINTS / "quantizers/mfa-syllables-10k"
        )
        assert torch.equal(
            q_mfa_new(mfa_new.segment_features, mfa_new.segment_pad_mask),
            q_mfa_ref(mfa_ref.segment_features, mfa_ref.segment_pad_mask),
        )

    for hz, pool_size, q_name in [(5, 10, "fixed-5hz-10k"), (10, 5, "fixed-10hz-10k")]:
        with torch.inference_mode():
            fx_new = FixedPooler(FixedPoolerConfig(pool_size=pool_size))(
                out_new.all_hidden_states, out_new.seqlens
            )
            fx_ref = ParentFixedPooler(ParentFixedPoolerConfig(pool_size=pool_size))(
                out_ref.all_hidden_states, out_ref.seqlens
            )
            assert torch.equal(fx_new.segment_indices, fx_ref.segment_indices), (
                f"fixed-{hz}hz indices"
            )
            assert torch.equal(fx_new.segment_features, fx_ref.segment_features), (
                f"fixed-{hz}hz features"
            )

            q_fx_new = FeatureQuantizer.from_pretrained(
                CHECKPOINTS / "quantizers" / q_name
            )
            q_fx_ref = ParentFeatureQuantizer.from_pretrained(
                CHECKPOINTS / "quantizers" / q_name
            )
            assert torch.equal(
                q_fx_new(fx_new.segment_features, fx_new.segment_pad_mask),
                q_fx_ref(fx_ref.segment_features, fx_ref.segment_pad_mask),
            )

    lm_ckpt = CHECKPOINTS / "opt125m/zerosyl-10k/zerosyl-10k.pt"
    lm = load_opt_lm(lm_ckpt)
    zs_units = u_zs_new[~zs_new.segment_pad_mask]
    collapsed_new = collapse_consecutive_sil_tensor(zs_units, q_zs_new.sil_token_id)
    collapsed_ref = parent_collapse(zs_units, q_zs_ref.sil_token_id)
    assert torch.equal(collapsed_new, collapsed_ref)
    bos = torch.tensor([[lm.config.bos_token_id]], dtype=torch.long)
    tok = torch.cat([bos, collapsed_new.unsqueeze(0)], dim=1)
    with torch.inference_mode():
        logits = lm(tok).logits
    assert logits.shape[0] == 1 and logits.shape[1] == tok.shape[1]


@pytest.mark.skipif(
    not (_has_checkpoints() and _has_onnx_weights()),
    reason="checkpoints or ONNX weights not present",
)
@pytest.mark.parametrize("stem", ["sample", "1272-128104-0001"])
def test_onnx_matches_pytorch(stem: str) -> None:
    import onnxruntime as ort
    from export_onnx import BOUNDARY_LAYER, OUTPUT_LAYER, layer_tensors

    wav = (
        AudioDecoder(SAMPLES / f"{stem}.flac", sample_rate=16_000, num_channels=1)
        .get_all_samples()
        .data.unsqueeze(0)
    )
    tg_path = SAMPLES / f"{stem}.TextGrid"

    wavlm = WavLMEncoder.from_unilm_checkpoint(
        str(CHECKPOINTS / "WavLM-Large.pt"), num_layers=22
    )
    spool_pooler = SpoolPooler.from_pretrained(
        CHECKPOINTS / "spool-syllables-boundary_layer-13.pt"
    )
    spool_words_pooler = SpoolPooler.from_pretrained(
        CHECKPOINTS / "spool-words-boundary_layer-22.pt"
    )
    quantizers = {
        "zerosyl": FeatureQuantizer.from_pretrained(
            CHECKPOINTS / "quantizers/zerosyl-10k"
        ),
        "spool": FeatureQuantizer.from_pretrained(
            CHECKPOINTS / "quantizers/spool-syllables-10k"
        ),
        "fixed_5hz": FeatureQuantizer.from_pretrained(
            CHECKPOINTS / "quantizers/fixed-5hz-10k"
        ),
        "fixed_10hz": FeatureQuantizer.from_pretrained(
            CHECKPOINTS / "quantizers/fixed-10hz-10k"
        ),
        "mfa": FeatureQuantizer.from_pretrained(
            CHECKPOINTS / "quantizers/mfa-syllables-10k"
        ),
    }

    with torch.inference_mode():
        enc = wavlm(wav)
        zs_out = ZeroSylPooler()(enc.all_hidden_states, enc.seqlens)
        zs_u_pt = quantizers["zerosyl"](
            zs_out.segment_features, zs_out.segment_pad_mask
        )[~zs_out.segment_pad_mask]

        sp_out = spool_pooler(enc.all_hidden_states, enc.seqlens)
        sp_u_pt = quantizers["spool"](sp_out.segment_features, sp_out.segment_pad_mask)[
            ~sp_out.segment_pad_mask
        ]

        spw_out = spool_words_pooler(enc.all_hidden_states, enc.seqlens)

        f5_out = FixedPooler(FixedPoolerConfig(pool_size=10))(
            enc.all_hidden_states, enc.seqlens
        )
        f5_u_pt = quantizers["fixed_5hz"](
            f5_out.segment_features, f5_out.segment_pad_mask
        )[~f5_out.segment_pad_mask]

        f10_out = FixedPooler(FixedPoolerConfig(pool_size=5))(
            enc.all_hidden_states, enc.seqlens
        )
        f10_u_pt = quantizers["fixed_10hz"](
            f10_out.segment_features, f10_out.segment_pad_mask
        )[~f10_out.segment_pad_mask]

        ts = load_timestamps_from_textgrid(tg_path, "syllables")
        mfa_out = TimestampPooler()(enc.all_hidden_states, enc.seqlens, [ts])
        mfa_u_pt = quantizers["mfa"](
            mfa_out.segment_features, mfa_out.segment_pad_mask
        )[~mfa_out.segment_pad_mask]

    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 8
    opts.inter_op_num_threads = 1

    def sess(name: str):
        return ort.InferenceSession(
            str(WEIGHTS / name), opts, providers=["CPUExecutionProvider"]
        )

    hidden = sess("onnx-frontend.onnx").run(None, {"wav": wav.numpy()})[0]
    bias = sess("onnx-position_bias.onnx").run(None, {"hidden": hidden})[0]
    layer_sess = sess("onnx-layer.onnx")
    current = hidden
    layer13 = layer22 = None
    for idx, layer in enumerate(wavlm.layers):
        feeds = {"hidden": current, "position_bias": bias}
        for name, tensor in layer_tensors(layer).items():
            feeds[name] = tensor.numpy()
        current = layer_sess.run(None, feeds)[0]
        if idx == BOUNDARY_LAYER - 1:
            layer13 = current
        if idx == OUTPUT_LAYER - 1:
            layer22 = current

    # ZeroSyl
    zs_raw, zs_smooth, zs_peaks, zs_segs, zs_u = sess(
        "onnx-postprocess_zerosyl.onnx"
    ).run(None, {"layer13": layer13, "layer22": layer22})
    assert np.allclose(zs_smooth, zs_out.norms_smooth.numpy(), atol=1e-4)
    assert np.array_equal(zs_segs, zs_out.segment_indices.numpy())
    assert np.array_equal(zs_u[:, : len(zs_u_pt)], zs_u_pt.numpy()[None, :])
    assert np.all(zs_u[:, len(zs_u_pt) :] == -1)
    assert np.array_equal(
        np.where(zs_peaks[0] == 1)[0], np.where(np.diff(zs_segs[0]) > 0)[0] + 1
    )

    # Spool (syllables)
    sp_cos, sp_sin, sp_smooth, sp_peaks, sp_segs, sp_u = sess(
        "onnx-postprocess_spool.onnx"
    ).run(None, {"layer13": layer13, "layer22": layer22})
    phasor_pt = sp_out.phasor.numpy()
    phasor_norm = np.maximum(np.linalg.norm(phasor_pt, axis=-1), 1e-9)
    assert np.allclose(sp_cos, phasor_pt[..., 0] / phasor_norm, atol=2e-3)
    assert np.allclose(sp_sin, phasor_pt[..., 1] / phasor_norm, atol=2e-3)
    assert np.allclose(sp_smooth, sp_out.cos_smooth.numpy(), atol=1e-4)
    assert np.array_equal(sp_segs, sp_out.segment_indices.numpy())
    assert np.array_equal(sp_u[:, : len(sp_u_pt)], sp_u_pt.numpy()[None, :])
    assert np.all(sp_u[:, len(sp_u_pt) :] == -1)
    assert np.array_equal(
        np.where(sp_peaks[0] == 1)[0], np.where(np.diff(sp_segs[0]) > 0)[0] + 1
    )

    # Spool Words (bonus, boundary-only, layer 22)
    spw_cos, spw_sin, spw_smooth, spw_peaks, spw_segs = sess(
        "onnx-postprocess_spool_words.onnx"
    ).run(None, {"boundary_features": layer22})
    assert np.allclose(spw_smooth, spw_out.cos_smooth.numpy(), atol=1e-4)
    assert np.array_equal(spw_segs, spw_out.segment_indices.numpy())
    assert np.array_equal(
        np.where(spw_peaks[0] == 1)[0], np.where(np.diff(spw_segs[0]) > 0)[0] + 1
    )

    # Fixed 5 Hz & Fixed 10 Hz
    f5_segs, f5_u = sess("onnx-postprocess_fixed_5hz.onnx").run(
        None, {"layer22": layer22}
    )
    assert np.array_equal(f5_segs, f5_out.segment_indices.numpy())
    assert np.array_equal(f5_u[:, : len(f5_u_pt)], f5_u_pt.numpy()[None, :])
    assert np.all(f5_u[:, len(f5_u_pt) :] == -1)

    f10_segs, f10_u = sess("onnx-postprocess_fixed_10hz.onnx").run(
        None, {"layer22": layer22}
    )
    assert np.array_equal(f10_segs, f10_out.segment_indices.numpy())
    assert np.array_equal(f10_u[:, : len(f10_u_pt)], f10_u_pt.numpy()[None, :])
    assert np.all(f10_u[:, len(f10_u_pt) :] == -1)

    # MFA
    mfa_u = sess("onnx-postprocess_mfa.onnx").run(
        None, {"layer22": layer22, "segment_indices": mfa_out.segment_indices.numpy()}
    )[0]
    assert np.array_equal(mfa_u[:, : len(mfa_u_pt)], mfa_u_pt.numpy()[None, :])
    assert np.all(mfa_u[:, len(mfa_u_pt) :] == -1)
