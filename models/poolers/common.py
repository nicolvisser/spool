import torch


def box_smooth_1d(
    signal: torch.Tensor,
    window_size: int,
    seqlens: torch.Tensor | None = None,
) -> torch.Tensor:
    assert window_size % 2 == 1, f"got window_size {window_size}"
    assert window_size > 2, f"got window_size {window_size}"

    device = signal.device

    if seqlens is not None:
        # Replicate each row's last valid frame into its padded region so the
        # smoothing window near seqlen sees the same values as an unpadded run
        # (where replicate-padding extends the true last frame).
        positions = torch.arange(signal.size(1), device=device)
        gather_indices = torch.minimum(positions.unsqueeze(0), seqlens.unsqueeze(1) - 1)
        signal = signal.gather(1, gather_indices)

    kernel = (
        torch.ones(1, 1, window_size, device=device, dtype=signal.dtype) / window_size
    )
    pad_len = window_size // 2
    x_padded = torch.nn.functional.pad(
        signal.unsqueeze(1), (pad_len, pad_len), mode="replicate"
    )
    return torch.nn.functional.conv1d(x_padded, kernel).squeeze(1)


def normalize_boundaries(boundaries: torch.Tensor) -> torch.Tensor:
    """Prepare upper-bound cuts for torch.bucketize.

    Consecutive duplicates are removed. Non-positive bounds are dropped: a cut at
    0 creates a spurious one-frame first segment, and segment 0 already covers
    everything before the first positive upper bound.
    """
    boundaries = torch.unique_consecutive(boundaries)
    return boundaries[boundaries > 0]


def build_segment_indices(
    boundaries_list: list[torch.Tensor],
    seqlens: torch.Tensor,
    max_seqlen: int,
    device: torch.device,
) -> torch.Tensor:
    (B,) = seqlens.shape

    time_steps = torch.arange(max_seqlen, device=device)
    segment_indices = torch.stack(
        [
            torch.bucketize(time_steps, normalize_boundaries(boundaries), right=True)
            for boundaries in boundaries_list
        ]
    )

    valid_mask = time_steps.unsqueeze(0) < seqlens.unsqueeze(1)
    return torch.where(valid_mask, segment_indices, torch.tensor(-1, device=device))


def build_segment_pad_mask(segment_indices: torch.Tensor) -> torch.Tensor:
    num_segments = segment_indices.amax(dim=-1).clamp(min=-1) + 1
    max_segments = int(num_segments.amax().item())
    return torch.arange(
        max_segments, device=segment_indices.device
    ) >= num_segments.unsqueeze(1)


def segment_assignment_to_spans(assignment: torch.Tensor) -> torch.Tensor:
    """Convert a 1D frame→segment-id assignment into ``(N, 3)`` spans.

    Columns are ``[start_inclusive, end_exclusive, unit_id]`` with ``unit_id``
    set to ``-1`` (dummy placeholder). Frames with assignment ``-1`` are ignored.
    """
    assert assignment.ndim == 1, (
        f"Expected 1D assignment, got shape {tuple(assignment.shape)}"
    )

    valid = assignment >= 0
    if not torch.any(valid):
        return torch.zeros(0, 3, dtype=torch.long, device=assignment.device)

    ids = assignment[valid]
    positions = torch.arange(assignment.numel(), device=assignment.device)[valid]
    n_segments = int(ids.amax().item()) + 1

    starts = torch.full(
        (n_segments,), fill_value=-1, dtype=torch.long, device=assignment.device
    )
    ends = torch.full(
        (n_segments,), fill_value=-1, dtype=torch.long, device=assignment.device
    )

    # First occurrence → start; last occurrence + 1 → end (ids are contiguous 0..N-1).
    for seg_id in range(n_segments):
        mask = ids == seg_id
        assert torch.any(mask), (
            f"Segment id {seg_id} missing from assignment (N={n_segments})"
        )
        seg_positions = positions[mask]
        starts[seg_id] = seg_positions[0]
        ends[seg_id] = seg_positions[-1] + 1

    units = torch.full(
        (n_segments,), fill_value=-1, dtype=torch.long, device=assignment.device
    )
    return torch.stack([starts, ends, units], dim=1)


def meanpool(
    features: torch.Tensor,
    segment_indices: torch.Tensor,
) -> torch.Tensor:
    segment_pad_mask = build_segment_pad_mask(segment_indices)
    B, max_segments = segment_pad_mask.shape
    _, _, D = features.shape

    sums = torch.zeros(B, max_segments, D, device=features.device, dtype=features.dtype)
    counts = torch.zeros(
        B, max_segments, 1, device=features.device, dtype=features.dtype
    )

    valid_mask = segment_indices != -1
    safe_indices = segment_indices.clone()
    safe_indices[~valid_mask] = 0

    scatter_indices = safe_indices.unsqueeze(-1).expand(-1, -1, D)
    scatter_indices_counts = safe_indices.unsqueeze(-1)

    masked_features = features * valid_mask.unsqueeze(-1)
    masked_counts = valid_mask.unsqueeze(-1).to(features.dtype)

    sums.scatter_add_(1, scatter_indices, masked_features)
    counts.scatter_add_(1, scatter_indices_counts, masked_counts)

    pooled_features = sums / counts.clamp(min=1.0)
    return pooled_features * (~segment_pad_mask).unsqueeze(-1).to(features.dtype)
