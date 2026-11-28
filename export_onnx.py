"""Export WavLM-Large (22 layers) and all pooler/quantizer heads to ONNX for the browser demo.

Run from the ``spool/`` directory using a Python environment with ``onnx``,
``onnxruntime``, and ``onnxscript`` installed::

    python export_onnx.py
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from models import (
    DEFAULT_SAMPLE_RATE,
    WAVLM_CENTER_PAD,
    WAVLM_CONV_HOP,
    FeatureQuantizer,
    FixedPooler,
    FixedPoolerConfig,
    SpoolPooler,
    TimestampPooler,
    WavLMEncoder,
    ZeroSylPooler,
    load_audio,
    load_timestamps_from_textgrid,
)

ROOT = Path(__file__).resolve().parent
CHECKPOINTS = ROOT / "checkpoints"
SAMPLES = ROOT / "samples"
DEFAULT_OUT = ROOT / "demo" / "weights"

NUM_LAYERS = 22
BOUNDARY_LAYER = 13
OUTPUT_LAYER = 22
HIDDEN = 1024
HEADS = 16
HEAD_DIM = HIDDEN // HEADS
BUCKETS = 320
MAX_BUCKET_DISTANCE = 800
LAYER_NORM_EPS = 1e-5
NORM_EPS = 1e-9
WINDOW = 3
MAX_SECONDS = 10

LAYER_WEIGHT_NAMES = [
    "q_weight",
    "q_bias",
    "k_weight",
    "k_bias",
    "v_weight",
    "v_bias",
    "o_weight",
    "o_bias",
    "gru_const",
    "gru_weight",
    "gru_bias",
    "attn_ln_weight",
    "attn_ln_bias",
    "ffn_ln_weight",
    "ffn_ln_bias",
    "fc1_weight",
    "fc1_bias",
    "fc2_weight",
    "fc2_bias",
]


def _as_int(value: int | tuple[int, ...]) -> int:
    return int(value[0]) if isinstance(value, tuple) else int(value)


class ExportFrontend(nn.Module):
    """Waveform [1, 1, T] -> WavLM residual stream entering transformer layer 1."""

    def __init__(self, encoder: WavLMEncoder):
        super().__init__()
        self.feature_extractor = encoder.feature_extractor
        self.feature_projection = encoder.feature_projection
        source = encoder.pos_conv_embed.conv
        self.num_pad_remove = int(encoder.pos_conv_embed.num_pad_remove)
        self.pos_conv = nn.Conv1d(
            source.in_channels,
            source.out_channels,
            _as_int(source.kernel_size),
            stride=_as_int(source.stride),
            padding=_as_int(source.padding),
            groups=source.groups,
            bias=source.bias is not None,
        )
        with torch.no_grad():
            self.pos_conv.weight.copy_(source.weight.detach())
            if source.bias is not None:
                self.pos_conv.bias.copy_(source.bias.detach())
        self.hop = WAVLM_CONV_HOP
        self.center = WAVLM_CENTER_PAD

    def forward(self, wav: torch.Tensor) -> torch.Tensor:
        wav = F.layer_norm(wav, wav.shape[1:])
        remainder = wav.shape[-1] % self.hop
        right = self.hop - remainder
        wav = torch.cat([wav, wav.new_zeros(wav.shape[0], wav.shape[1], right)], dim=-1)
        side = wav.new_zeros(wav.shape[0], wav.shape[1], self.center)
        wav = torch.cat([side, wav, side], dim=-1)

        hidden = self.feature_extractor(wav).transpose(1, 2)
        hidden = self.feature_projection(hidden)
        positional = self.pos_conv(hidden.transpose(1, 2))
        if self.num_pad_remove > 0:
            positional = positional[:, :, : -self.num_pad_remove]
        positional = F.gelu(positional).transpose(1, 2)
        return hidden + positional


def relative_position_bucket(
    relative_positions: torch.Tensor,
    num_buckets: int = BUCKETS,
    max_distance: int = MAX_BUCKET_DISTANCE,
) -> torch.Tensor:
    num_buckets = num_buckets // 2
    relative_buckets = (relative_positions > 0).to(torch.long) * num_buckets
    relative_positions = torch.abs(relative_positions)

    max_exact = num_buckets // 2
    is_small = relative_positions < max_exact

    relative_positions_if_large = torch.log(relative_positions.float() / max_exact)
    relative_positions_if_large = relative_positions_if_large / math.log(
        max_distance / max_exact
    )
    relative_positions_if_large = relative_positions_if_large * (num_buckets - max_exact)
    relative_position_if_large = (max_exact + relative_positions_if_large).to(torch.long)
    relative_position_if_large = torch.min(
        relative_position_if_large,
        torch.full_like(relative_position_if_large, num_buckets - 1),
    )
    return relative_buckets + torch.where(
        is_small, relative_positions, relative_position_if_large
    )


class ExportPositionBias(nn.Module):
    def __init__(self, embedding: torch.Tensor):
        super().__init__()
        self.rel_attn_embed = nn.Embedding(BUCKETS, HEADS)
        with torch.no_grad():
            self.rel_attn_embed.weight.copy_(embedding)

    def forward(self, hidden: torch.Tensor) -> torch.Tensor:
        time = hidden.shape[1]
        context = torch.arange(time, dtype=torch.long, device=hidden.device)
        memory = torch.arange(time, dtype=torch.long, device=hidden.device)
        relative = memory[None, :] - context[:, None]
        buckets = relative_position_bucket(relative, BUCKETS, MAX_BUCKET_DISTANCE)
        return self.rel_attn_embed(buckets).permute(2, 0, 1).contiguous()


def layer_tensors(layer: nn.Module) -> dict[str, torch.Tensor]:
    attention = layer.attention
    feed_forward = layer.feed_forward
    tensors = {
        "q_weight": attention.q_proj.weight,
        "q_bias": attention.q_proj.bias,
        "k_weight": attention.k_proj.weight,
        "k_bias": attention.k_proj.bias,
        "v_weight": attention.v_proj.weight,
        "v_bias": attention.v_proj.bias,
        "o_weight": attention.o_proj.weight,
        "o_bias": attention.o_proj.bias,
        "gru_const": attention.gru_rel_pos_const,
        "gru_weight": attention.gru_rel_pos_linear.weight,
        "gru_bias": attention.gru_rel_pos_linear.bias,
        "attn_ln_weight": layer.layer_norm.weight,
        "attn_ln_bias": layer.layer_norm.bias,
        "ffn_ln_weight": layer.final_layer_norm.weight,
        "ffn_ln_bias": layer.final_layer_norm.bias,
        "fc1_weight": feed_forward.intermediate_dense.weight,
        "fc1_bias": feed_forward.intermediate_dense.bias,
        "fc2_weight": feed_forward.output_dense.weight,
        "fc2_bias": feed_forward.output_dense.bias,
    }
    return {
        name: tensors[name].detach().to(dtype=torch.float32).contiguous()
        for name in LAYER_WEIGHT_NAMES
    }


class ExportLayer(nn.Module):
    def forward(
        self,
        hidden: torch.Tensor,
        position_bias: torch.Tensor,
        q_weight: torch.Tensor,
        q_bias: torch.Tensor,
        k_weight: torch.Tensor,
        k_bias: torch.Tensor,
        v_weight: torch.Tensor,
        v_bias: torch.Tensor,
        o_weight: torch.Tensor,
        o_bias: torch.Tensor,
        gru_const: torch.Tensor,
        gru_weight: torch.Tensor,
        gru_bias: torch.Tensor,
        attn_ln_weight: torch.Tensor,
        attn_ln_bias: torch.Tensor,
        ffn_ln_weight: torch.Tensor,
        ffn_ln_bias: torch.Tensor,
        fc1_weight: torch.Tensor,
        fc1_bias: torch.Tensor,
        fc2_weight: torch.Tensor,
        fc2_bias: torch.Tensor,
    ) -> torch.Tensor:
        residual = hidden
        normed = F.layer_norm(
            hidden, (hidden.shape[-1],), attn_ln_weight, attn_ln_bias, LAYER_NORM_EPS
        )
        batch, time, embed = normed.shape

        def project(weight: torch.Tensor, bias: torch.Tensor) -> torch.Tensor:
            return (
                F.linear(normed, weight, bias)
                .view(batch, time, HEADS, HEAD_DIM)
                .transpose(1, 2)
            )

        query = project(q_weight, q_bias)
        key = project(k_weight, k_bias)
        value = project(v_weight, v_bias)

        gated = normed.view(batch, time, HEADS, HEAD_DIM).permute(0, 2, 1, 3)
        projected = F.linear(gated, gru_weight, gru_bias)
        projected = projected.view(batch, HEADS, time, 2, 4).sum(-1)
        gate_a, gate_b = torch.sigmoid(projected).chunk(2, dim=-1)
        gate = gate_a * (gate_b * gru_const - 1.0) + 2.0
        gated_bias = (gate.reshape(batch * HEADS, time, 1) * position_bias).view(
            batch, HEADS, time, time
        )

        scores = torch.matmul(query * (HEAD_DIM**-0.5), key.transpose(-2, -1))
        weights = torch.softmax(scores + gated_bias, dim=-1)
        mixed = F.linear(
            torch.matmul(weights, value).transpose(1, 2).contiguous().view(batch, time, embed),
            o_weight,
            o_bias,
        )

        hidden = residual + mixed
        ffn = F.layer_norm(hidden, (embed,), ffn_ln_weight, ffn_ln_bias, LAYER_NORM_EPS)
        ffn = F.linear(F.gelu(F.linear(ffn, fc1_weight, fc1_bias)), fc2_weight, fc2_bias)
        return hidden + ffn


def box_smooth_3(signal: torch.Tensor) -> torch.Tensor:
    padded = torch.cat([signal[:, :1], signal, signal[:, -1:]], dim=-1)
    kernel = signal.new_full((1, 1, WINDOW), 1.0 / WINDOW)
    return F.conv1d(padded.unsqueeze(1), kernel).squeeze(1)


def peak_mask(signal: torch.Tensor, prominence: float) -> torch.Tensor:
    batch, time = signal.shape
    is_peak = torch.zeros(batch, time, dtype=torch.bool, device=signal.device)
    is_peak[:, 1:-1] = (signal[:, 1:-1] > signal[:, :-2]) & (
        signal[:, 1:-1] > signal[:, 2:]
    )

    index = torch.arange(time, device=signal.device)
    candidate = signal.unsqueeze(-1)
    scanned = signal.unsqueeze(-2)
    higher = scanned > candidate
    column = index.view(1, 1, time)
    row = index.view(1, time, 1)

    left_higher = higher & (column < row)
    left_bounds = torch.where(left_higher, column, -1).amax(dim=-1) + 1
    valid_left = (column >= left_bounds.unsqueeze(-1)) & (column <= row)
    left_min = torch.where(valid_left, scanned, torch.inf).amin(dim=-1)

    right_higher = higher & (column > row)
    right_bounds = torch.where(right_higher, column, 1_000_000).amin(dim=-1) - 1
    right_bounds = torch.minimum(right_bounds, index[-1])
    valid_right = (column >= row) & (column <= right_bounds.unsqueeze(-1))
    right_min = torch.where(valid_right, scanned, torch.inf).amin(dim=-1)

    prominences = signal - torch.maximum(left_min, right_min)
    return is_peak & (prominences > prominence)


def mean_pool_segments(
    features: torch.Tensor, segment_indices: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    batch, time, dim = features.shape
    valid_mask = segment_indices >= 0
    safe_indices = torch.where(valid_mask, segment_indices, torch.zeros_like(segment_indices))
    masked_features = features * valid_mask.unsqueeze(-1).to(features.dtype)
    masked_ones = valid_mask.unsqueeze(-1).to(features.dtype)

    index = safe_indices.unsqueeze(-1).expand(batch, time, dim)
    sums = torch.zeros(batch, time, dim, dtype=features.dtype, device=features.device)
    counts = torch.zeros(batch, time, 1, dtype=features.dtype, device=features.device)
    sums = sums.scatter_add(1, index, masked_features)
    counts = counts.scatter_add(1, safe_indices.unsqueeze(-1), masked_ones)
    pooled = sums / counts.clamp(min=1.0)
    return pooled, counts.squeeze(-1) > 0


def quantize_pooled(
    pooled: torch.Tensor,
    valid: torch.Tensor,
    codebook: torch.Tensor,
    mapping: torch.Tensor,
) -> torch.Tensor:
    normalized = F.normalize(pooled, p=2.0, dim=-1)
    normalized = F.normalize(normalized, p=2.0, dim=-1)
    ids = torch.matmul(normalized, codebook.transpose(0, 1)).argmax(dim=-1)
    units = mapping[ids]
    return torch.where(valid, units, units.new_full((), -1))


class ExportZeroSylPostprocess(nn.Module):
    def __init__(self, codebook: torch.Tensor, mapping: torch.Tensor):
        super().__init__()
        self.register_buffer("codebook", codebook.detach().to(torch.float32).contiguous())
        self.register_buffer("mapping", mapping.detach().to(torch.int64).contiguous())

    def forward(
        self, layer13: torch.Tensor, layer22: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        boundary = layer13.to(torch.float32)
        features = layer22.to(torch.float32)
        norms = torch.linalg.vector_norm(boundary, dim=-1)
        mean = norms.mean(dim=-1, keepdim=True)
        var = (norms - mean).pow(2).mean(dim=-1, keepdim=True)
        norms_raw = (norms - mean) / (var.sqrt() + NORM_EPS)
        norms_smooth = box_smooth_3(norms_raw)
        peaks = peak_mask(norms_smooth, prominence=0.45)
        segments = peaks.to(torch.int64).cumsum(dim=-1)
        pooled, valid = mean_pool_segments(features, segments)
        units = quantize_pooled(pooled, valid, self.codebook, self.mapping)
        return norms_raw, norms_smooth, peaks.to(torch.int64), segments, units


class ExportSpoolPostprocess(nn.Module):
    def __init__(
        self,
        weight: torch.Tensor,
        bias: torch.Tensor,
        codebook: torch.Tensor,
        mapping: torch.Tensor,
    ):
        super().__init__()
        self.register_buffer("weight", weight.detach().to(torch.float32).contiguous())
        self.register_buffer("bias", bias.detach().to(torch.float32).contiguous())
        self.register_buffer("codebook", codebook.detach().to(torch.float32).contiguous())
        self.register_buffer("mapping", mapping.detach().to(torch.int64).contiguous())

    def forward(
        self, layer13: torch.Tensor, layer22: torch.Tensor
    ) -> tuple[
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
    ]:
        boundary = layer13.to(torch.float32)
        features = layer22.to(torch.float32)
        phasor = F.linear(boundary, self.weight, self.bias)
        norms = torch.linalg.vector_norm(phasor, dim=-1).clamp(min=NORM_EPS)
        cos_raw = phasor[..., 0] / norms
        sin_raw = phasor[..., 1] / norms
        cos_smooth = box_smooth_3(cos_raw)
        peaks = peak_mask(cos_smooth, prominence=0.2)
        segments = peaks.to(torch.int64).cumsum(dim=-1)
        pooled, valid = mean_pool_segments(features, segments)
        units = quantize_pooled(pooled, valid, self.codebook, self.mapping)
        return cos_raw, sin_raw, cos_smooth, peaks.to(torch.int64), segments, units


class ExportSpoolBoundariesOnly(nn.Module):
    """Boundary-only Spool phasor predictor (e.g., word-level bonus model without a quantizer)."""

    def __init__(self, weight: torch.Tensor, bias: torch.Tensor):
        super().__init__()
        self.register_buffer("weight", weight.detach().to(torch.float32).contiguous())
        self.register_buffer("bias", bias.detach().to(torch.float32).contiguous())

    def forward(
        self, boundary_features: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        boundary = boundary_features.to(torch.float32)
        phasor = F.linear(boundary, self.weight, self.bias)
        norms = torch.linalg.vector_norm(phasor, dim=-1).clamp(min=NORM_EPS)
        cos_raw = phasor[..., 0] / norms
        sin_raw = phasor[..., 1] / norms
        cos_smooth = box_smooth_3(cos_raw)
        peaks = peak_mask(cos_smooth, prominence=0.2)
        segments = peaks.to(torch.int64).cumsum(dim=-1)
        return cos_raw, sin_raw, cos_smooth, peaks.to(torch.int64), segments


class ExportFixedPostprocess(nn.Module):
    def __init__(self, pool_size: int, codebook: torch.Tensor, mapping: torch.Tensor):
        super().__init__()
        self.pool_size = int(pool_size)
        self.register_buffer("codebook", codebook.detach().to(torch.float32).contiguous())
        self.register_buffer("mapping", mapping.detach().to(torch.int64).contiguous())

    def forward(self, layer22: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        features = layer22.to(torch.float32)
        batch, time, _ = features.shape
        p = self.pool_size
        positions = torch.arange(time, device=features.device)
        num_segments = time // p
        max_covered = num_segments * p
        uncovered = positions.unsqueeze(0) >= max_covered
        segment_indices = torch.where(
            uncovered,
            torch.full((batch, time), -1, dtype=torch.int64, device=features.device),
            (positions // p).unsqueeze(0).expand(batch, time),
        )
        pooled = F.avg_pool1d(
            features.transpose(1, 2), kernel_size=p, stride=p, ceil_mode=False
        ).transpose(1, 2)
        valid = torch.ones(batch, pooled.shape[1], dtype=torch.bool, device=features.device)
        units_short = quantize_pooled(pooled, valid, self.codebook, self.mapping)
        pad_len = time - units_short.shape[1]
        units = F.pad(units_short, (0, pad_len), value=-1)
        return segment_indices, units


class ExportMfaPostprocess(nn.Module):
    def __init__(self, codebook: torch.Tensor, mapping: torch.Tensor):
        super().__init__()
        self.register_buffer("codebook", codebook.detach().to(torch.float32).contiguous())
        self.register_buffer("mapping", mapping.detach().to(torch.int64).contiguous())

    def forward(
        self, layer22: torch.Tensor, segment_indices: torch.Tensor
    ) -> torch.Tensor:
        features = layer22.to(torch.float32)
        pooled, valid = mean_pool_segments(features, segment_indices)
        return quantize_pooled(pooled, valid, self.codebook, self.mapping)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def pack_float_tensors(
    path: Path,
    tensors: dict[str, torch.Tensor],
    dtype: str = "float16",
) -> list[dict]:
    np_dtype = np.float16 if dtype == "float16" else np.float32
    blobs: list[bytes] = []
    offset = 0
    specs: list[dict] = []
    for name, tensor in tensors.items():
        array = tensor.detach().cpu().contiguous().numpy().astype(np_dtype, copy=False)
        raw = array.tobytes()
        padding = (-offset) % 8
        if padding:
            blobs.append(b"\0" * padding)
            offset += padding
        specs.append(
            {
                "name": name,
                "dtype": dtype,
                "shape": [int(dim) for dim in array.shape],
                "offset": offset,
                "nbytes": len(raw),
            }
        )
        blobs.append(raw)
        offset += len(raw)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"".join(blobs))
    return specs


def save_onnx(model, args, path: Path, input_names, output_names, dynamic_shapes) -> None:
    print(f"exporting {path.name}", flush=True)
    program = torch.onnx.export(
        model,
        args,
        dynamo=True,
        external_data=False,
        input_names=input_names,
        output_names=output_names,
        dynamic_shapes=dynamic_shapes,
        opset_version=18,
        optimize=False,
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    program.save(path, external_data=False)


def file_entry(path: Path, role: str, bundle: str, **extra) -> dict:
    entry = {
        "name": path.name,
        "role": role,
        "bundle": bundle,
        "sha256": sha256_file(path),
        "bytes": path.stat().st_size,
    }
    entry.update(extra)
    return entry


def verify_onnx(
    out_dir: Path,
    wavlm: WavLMEncoder,
    spool_pooler: SpoolPooler,
    spool_words_pooler: SpoolPooler,
    quantizers: dict[str, FeatureQuantizer],
) -> None:
    import onnxruntime as ort

    wav = load_audio(SAMPLES / "sample.flac").unsqueeze(0).unsqueeze(0)
    with torch.inference_mode():
        enc = wavlm(wav)
        zs_pool = ZeroSylPooler()
        zs_out = zs_pool(enc.all_hidden_states, enc.seqlens)
        zs_units = quantizers["zerosyl"].forward(zs_out.segment_features, zs_out.segment_pad_mask)[~zs_out.segment_pad_mask]

        sp_out = spool_pooler(enc.all_hidden_states, enc.seqlens)
        sp_units = quantizers["spool"].forward(sp_out.segment_features, sp_out.segment_pad_mask)[~sp_out.segment_pad_mask]

        spw_out = spool_words_pooler(enc.all_hidden_states, enc.seqlens)

        f5_pool = FixedPooler(FixedPoolerConfig(pool_size=10))
        f5_out = f5_pool(enc.all_hidden_states, enc.seqlens)
        f5_units = quantizers["fixed_5hz"].forward(f5_out.segment_features, f5_out.segment_pad_mask)[~f5_out.segment_pad_mask]

        f10_pool = FixedPooler(FixedPoolerConfig(pool_size=5))
        f10_out = f10_pool(enc.all_hidden_states, enc.seqlens)
        f10_units = quantizers["fixed_10hz"].forward(f10_out.segment_features, f10_out.segment_pad_mask)[~f10_out.segment_pad_mask]

        mfa_ts = load_timestamps_from_textgrid(SAMPLES / "sample.TextGrid", "syllables")
        mfa_pool = TimestampPooler()
        mfa_out = mfa_pool(enc.all_hidden_states, enc.seqlens, [mfa_ts])
        mfa_units = quantizers["mfa"].forward(mfa_out.segment_features, mfa_out.segment_pad_mask)[~mfa_out.segment_pad_mask]

    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 8
    opts.inter_op_num_threads = 1

    def sess(name: str):
        return ort.InferenceSession(str(out_dir / name), opts, providers=["CPUExecutionProvider"])

    hidden = sess("onnx-frontend.onnx").run(None, {"wav": wav.numpy()})[0]
    bias = sess("onnx-position_bias.onnx").run(None, {"hidden": hidden})[0]
    layer_sess = sess("onnx-layer.onnx")

    current = hidden
    layer13 = layer22 = None
    manifest = json.loads((out_dir / "onnx-manifest.json").read_text())
    for idx in range(len(wavlm.layers)):
        fspec = next(f for f in manifest["files"] if f["role"] == "layer" and f["layer"] == idx)
        raw_bytes = (out_dir / fspec["name"]).read_bytes()
        feeds = {"hidden": current, "position_bias": bias}
        for spec in fspec["tensors"]:
            np_dt = np.float16 if spec["dtype"] == "float16" else np.float32
            arr = np.frombuffer(
                raw_bytes,
                dtype=np_dt,
                count=spec["nbytes"] // np.dtype(np_dt).itemsize,
                offset=spec["offset"],
            ).reshape(spec["shape"])
            feeds[spec["name"]] = arr.astype(np.float32, copy=False)
        current = layer_sess.run(None, feeds)[0]
        if idx == BOUNDARY_LAYER - 1:
            layer13 = current
        if idx == OUTPUT_LAYER - 1:
            layer22 = current

    assert layer13 is not None and layer22 is not None

    # ZeroSyl
    zs_norms_raw, zs_norms_smooth, zs_peaks, zs_segs, zs_u = sess("onnx-postprocess_zerosyl.onnx").run(
        None, {"layer13": layer13, "layer22": layer22}
    )
    assert np.allclose(zs_norms_smooth, zs_out.norms_smooth.numpy(), atol=1e-4)
    assert np.array_equal(zs_segs, zs_out.segment_indices.numpy())
    assert np.array_equal(zs_u[:, : len(zs_units)], zs_units.numpy()[None, :])
    assert np.all(zs_u[:, len(zs_units) :] == -1)

    # Spool
    sp_cos_raw, sp_sin_raw, sp_cos_smooth, sp_peaks, sp_segs, sp_u = sess("onnx-postprocess_spool.onnx").run(
        None, {"layer13": layer13, "layer22": layer22}
    )
    assert np.allclose(sp_cos_smooth, sp_out.cos_smooth.numpy(), atol=1e-4)
    assert np.array_equal(sp_segs, sp_out.segment_indices.numpy())
    assert np.array_equal(sp_u[:, : len(sp_units)], sp_units.numpy()[None, :])
    assert np.all(sp_u[:, len(sp_units) :] == -1)

    # Fixed 5 Hz
    f5_segs, f5_u = sess("onnx-postprocess_fixed_5hz.onnx").run(None, {"layer22": layer22})
    assert np.array_equal(f5_segs, f5_out.segment_indices.numpy())
    assert np.array_equal(f5_u[:, : len(f5_units)], f5_units.numpy()[None, :])
    assert np.all(f5_u[:, len(f5_units) :] == -1)

    # Fixed 10 Hz
    f10_segs, f10_u = sess("onnx-postprocess_fixed_10hz.onnx").run(None, {"layer22": layer22})
    assert np.array_equal(f10_segs, f10_out.segment_indices.numpy())
    assert np.array_equal(f10_u[:, : len(f10_units)], f10_units.numpy()[None, :])
    assert np.all(f10_u[:, len(f10_units) :] == -1)

    # MFA
    mfa_u = sess("onnx-postprocess_mfa.onnx").run(
        None, {"layer22": layer22, "segment_indices": mfa_out.segment_indices.numpy()}
    )[0]
    assert np.array_equal(mfa_u[:, : len(mfa_units)], mfa_units.numpy()[None, :])
    assert np.all(mfa_u[:, len(mfa_units) :] == -1)

    # Spool Words (bonus, boundary-only)
    spw_in = layer22 if spool_words_pooler.cfg.boundary_layer == 22 else layer13
    spw_cos, spw_sin, spw_smooth, spw_peaks, spw_segs = sess(
        "onnx-postprocess_spool_words.onnx"
    ).run(None, {"boundary_features": spw_in})
    assert np.allclose(spw_smooth, spw_out.cos_smooth.numpy(), atol=1e-4)
    assert np.array_equal(spw_segs, spw_out.segment_indices.numpy())

    print("ONNX verification passed (exact segment_indices and units on sample.flac)!")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--skip-verify", action="store_true")
    args = parser.parse_args()

    out_dir: Path = args.out
    out_dir.mkdir(parents=True, exist_ok=True)

    wavlm = WavLMEncoder.from_unilm_checkpoint(
        str(CHECKPOINTS / "WavLM-Large.pt"), num_layers=NUM_LAYERS
    )
    spool_pooler = SpoolPooler.from_pretrained(
        CHECKPOINTS / "spool-syllables-boundary_layer-13.pt"
    )
    spool_words_pooler = SpoolPooler.from_pretrained(
        CHECKPOINTS / "spool-words-boundary_layer-22.pt"
    )
    quantizers = {
        "zerosyl": FeatureQuantizer.from_pretrained(CHECKPOINTS / "quantizers/zerosyl-10k"),
        "spool": FeatureQuantizer.from_pretrained(CHECKPOINTS / "quantizers/spool-syllables-10k"),
        "fixed_5hz": FeatureQuantizer.from_pretrained(CHECKPOINTS / "quantizers/fixed-5hz-10k"),
        "fixed_10hz": FeatureQuantizer.from_pretrained(CHECKPOINTS / "quantizers/fixed-10hz-10k"),
        "mfa": FeatureQuantizer.from_pretrained(CHECKPOINTS / "quantizers/mfa-syllables-10k"),
    }

    from torch.export import Dim

    # 1. Backbone ONNX graphs
    save_onnx(
        ExportFrontend(wavlm).eval(),
        (torch.randn(1, 1, 16_000),),
        out_dir / "onnx-frontend.onnx",
        ["wav"],
        ["hidden"],
        {"wav": {2: Dim("samples", min=320, max=160_000)}},
    )
    save_onnx(
        ExportPositionBias(wavlm.layers[0].attention.rel_attn_embed.weight.detach()).eval(),
        (torch.randn(1, 32, HIDDEN),),
        out_dir / "onnx-position_bias.onnx",
        ["hidden"],
        ["position_bias"],
        {"hidden": {1: Dim("frames", min=8, max=520)}},
    )
    weights0 = layer_tensors(wavlm.layers[0])
    layer_frames = Dim("frames", min=8, max=520)
    save_onnx(
        ExportLayer().eval(),
        (
            torch.randn(1, 32, HIDDEN),
            torch.randn(HEADS, 32, 32),
            *[weights0[name] for name in LAYER_WEIGHT_NAMES],
        ),
        out_dir / "onnx-layer.onnx",
        ["hidden", "position_bias", *LAYER_WEIGHT_NAMES],
        ["hidden_out"],
        {
            "hidden": {1: layer_frames},
            "position_bias": {1: layer_frames, 2: layer_frames},
            **{name: None for name in LAYER_WEIGHT_NAMES},
        },
    )

    # 2. Per-system postprocess ONNX graphs
    post_frames = Dim("frames", min=10, max=520)
    save_onnx(
        ExportZeroSylPostprocess(
            quantizers["zerosyl"].kmeans.codebook, quantizers["zerosyl"].mapping
        ).eval(),
        (torch.randn(1, 32, HIDDEN), torch.randn(1, 32, HIDDEN)),
        out_dir / "onnx-postprocess_zerosyl.onnx",
        ["layer13", "layer22"],
        ["norms_raw", "norms_smooth", "peaks", "segment_indices", "units"],
        {"layer13": {1: post_frames}, "layer22": {1: post_frames}},
    )
    save_onnx(
        ExportSpoolPostprocess(
            spool_pooler.phasor_proj.weight,
            spool_pooler.phasor_proj.bias,
            quantizers["spool"].kmeans.codebook,
            quantizers["spool"].mapping,
        ).eval(),
        (torch.randn(1, 32, HIDDEN), torch.randn(1, 32, HIDDEN)),
        out_dir / "onnx-postprocess_spool.onnx",
        ["layer13", "layer22"],
        ["cos_raw", "sin_raw", "cos_smooth", "peaks", "segment_indices", "units"],
        {"layer13": {1: post_frames}, "layer22": {1: post_frames}},
    )
    save_onnx(
        ExportFixedPostprocess(
            10, quantizers["fixed_5hz"].kmeans.codebook, quantizers["fixed_5hz"].mapping
        ).eval(),
        (torch.randn(1, 32, HIDDEN),),
        out_dir / "onnx-postprocess_fixed_5hz.onnx",
        ["layer22"],
        ["segment_indices", "units"],
        {"layer22": {1: post_frames}},
    )
    save_onnx(
        ExportFixedPostprocess(
            5, quantizers["fixed_10hz"].kmeans.codebook, quantizers["fixed_10hz"].mapping
        ).eval(),
        (torch.randn(1, 32, HIDDEN),),
        out_dir / "onnx-postprocess_fixed_10hz.onnx",
        ["layer22"],
        ["segment_indices", "units"],
        {"layer22": {1: post_frames}},
    )
    save_onnx(
        ExportMfaPostprocess(
            quantizers["mfa"].kmeans.codebook, quantizers["mfa"].mapping
        ).eval(),
        (torch.randn(1, 32, HIDDEN), torch.zeros(1, 32, dtype=torch.int64)),
        out_dir / "onnx-postprocess_mfa.onnx",
        ["layer22", "segment_indices"],
        ["units"],
        {"layer22": {1: post_frames}, "segment_indices": {1: post_frames}},
    )
    save_onnx(
        ExportSpoolBoundariesOnly(
            spool_words_pooler.phasor_proj.weight,
            spool_words_pooler.phasor_proj.bias,
        ).eval(),
        (torch.randn(1, 32, HIDDEN),),
        out_dir / "onnx-postprocess_spool_words.onnx",
        ["boundary_features"],
        ["cos_raw", "sin_raw", "cos_smooth", "peaks", "segment_indices"],
        {"boundary_features": {1: post_frames}},
    )

    # 3. Pack transformer layer weights as flat binary files
    files: list[dict] = [
        file_entry(out_dir / "onnx-frontend.onnx", "frontend", "backbone"),
        file_entry(out_dir / "onnx-position_bias.onnx", "position_bias", "backbone"),
        file_entry(out_dir / "onnx-layer.onnx", "layer_graph", "backbone"),
        file_entry(out_dir / "onnx-postprocess_zerosyl.onnx", "postprocess", "zerosyl"),
        file_entry(out_dir / "onnx-postprocess_spool.onnx", "postprocess", "spool"),
        file_entry(out_dir / "onnx-postprocess_spool_words.onnx", "postprocess", "spool_words"),
        file_entry(out_dir / "onnx-postprocess_fixed_5hz.onnx", "postprocess", "fixed_5hz"),
        file_entry(out_dir / "onnx-postprocess_fixed_10hz.onnx", "postprocess", "fixed_10hz"),
        file_entry(out_dir / "onnx-postprocess_mfa.onnx", "postprocess", "mfa"),
    ]
    for idx, layer in enumerate(wavlm.layers):
        bin_path = out_dir / f"onnx-layer-{idx:02d}.bin"
        tensors = layer_tensors(layer)
        ordered = {name: tensors[name] for name in LAYER_WEIGHT_NAMES}
        specs = pack_float_tensors(bin_path, ordered)
        files.append(
            file_entry(bin_path, "layer", "backbone", layer=idx, tensors=specs)
        )

    id_material = "\n".join(f"{item['name']} {item['sha256']}" for item in files)
    bundles = [
        {
            "id": "backbone",
            "label": "WavLM-Large Backbone (22 layers, required)",
            "required": True,
            "bytes": sum(f["bytes"] for f in files if f["bundle"] == "backbone"),
        },
        {
            "id": "zerosyl",
            "label": "ZeroSyl (unsupervised, 10k)",
            "required": False,
            "bytes": sum(f["bytes"] for f in files if f["bundle"] == "zerosyl"),
        },
        {
            "id": "spool",
            "label": "Spool (supervised phasor, 10k)",
            "required": False,
            "bytes": sum(f["bytes"] for f in files if f["bundle"] == "spool"),
        },
        {
            "id": "fixed_5hz",
            "label": "Fixed 5 Hz (10k)",
            "required": False,
            "bytes": sum(f["bytes"] for f in files if f["bundle"] == "fixed_5hz"),
        },
        {
            "id": "fixed_10hz",
            "label": "Fixed 10 Hz (10k)",
            "required": False,
            "bytes": sum(f["bytes"] for f in files if f["bundle"] == "fixed_10hz"),
        },
        {
            "id": "mfa",
            "label": "MFA Oracle (10k, bundled samples)",
            "required": False,
            "bytes": sum(f["bytes"] for f in files if f["bundle"] == "mfa"),
        },
        {
            "id": "spool_words",
            "label": "Spool Words (bonus, boundary-only, layer 22)",
            "required": False,
            "bytes": sum(f["bytes"] for f in files if f["bundle"] == "spool_words"),
        },
    ]

    manifest = {
        "format": 2,
        "id": hashlib.sha256(id_material.encode()).hexdigest(),
        "total_bytes": int(sum(item["bytes"] for item in files)),
        "sample_rate": DEFAULT_SAMPLE_RATE,
        "hop": WAVLM_CONV_HOP,
        "num_layers": NUM_LAYERS,
        "boundary_layer": BOUNDARY_LAYER,
        "output_layer": OUTPUT_LAYER,
        "spool_words_layer": int(spool_words_pooler.cfg.boundary_layer),
        "max_seconds": MAX_SECONDS,
        "silence_ids": {name: int(q.sil_token_id) for name, q in quantizers.items()},
        "bundles": bundles,
        "files": files,
    }
    (out_dir / "onnx-manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"wrote {out_dir / 'onnx-manifest.json'} ({manifest['total_bytes'] / 1e9:.2f} GB)")

    if not args.skip_verify:
        verify_onnx(out_dir, wavlm, spool_pooler, spool_words_pooler, quantizers)


if __name__ == "__main__":
    main()
