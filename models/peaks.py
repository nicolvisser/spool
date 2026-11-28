"""Pure-PyTorch prominence peak detection (matches ``spoolers.models.peaks``)."""

import torch


def compute_contours(
    signal: torch.Tensor,
    unpadded_seqlens: torch.Tensor,
    peaks_row_indices: torch.Tensor,
    peaks_col_indices: torch.Tensor,
    peak_heights: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Find left and right contour bases for each candidate peak."""
    seqlen = signal.shape[1]
    n_peaks = peaks_row_indices.numel()

    idx = torch.arange(seqlen, device=signal.device).unsqueeze(0).expand(n_peaks, -1)
    peak_signals = signal[peaks_row_indices]
    higher_mask = peak_signals > peak_heights.unsqueeze(1)

    # --- left scan ---
    left_higher = higher_mask & (idx < peaks_col_indices.unsqueeze(1))
    left_bounds = (
        torch.where(left_higher, idx, torch.tensor(-1, device=signal.device)).max(
            dim=1
        )[0]
        + 1
    )
    valid_left = (idx >= left_bounds.unsqueeze(1)) & (
        idx <= peaks_col_indices.unsqueeze(1)
    )
    left_min = torch.where(
        valid_left, peak_signals, torch.tensor(float("inf"), device=signal.device)
    ).min(dim=1)[0]

    # --- right scan ---
    right_higher = higher_mask & (idx > peaks_col_indices.unsqueeze(1))
    right_bounds = (
        torch.where(right_higher, idx, torch.tensor(seqlen, device=signal.device)).min(
            dim=1
        )[0]
        - 1
    )
    right_bounds = torch.minimum(right_bounds, unpadded_seqlens[peaks_row_indices] - 1)
    valid_right = (idx >= peaks_col_indices.unsqueeze(1)) & (
        idx <= right_bounds.unsqueeze(1)
    )
    right_min = torch.where(
        valid_right, peak_signals, torch.tensor(float("inf"), device=signal.device)
    ).min(dim=1)[0]

    return left_min, right_min


def find_peaks(
    signal: torch.Tensor,
    prominence: float,
    seqlens: torch.Tensor | None = None,
) -> list[tuple[torch.Tensor, torch.Tensor]]:
    """Detect strict local maxima whose prominence strictly exceeds ``prominence``."""
    assert signal.dtype is torch.float32, f"got dtype {signal.dtype}"

    bsz, seqlen = signal.shape

    if seqlens is None:
        unpadded_seqlens = torch.full(
            (bsz,), seqlen, dtype=torch.long, device=signal.device
        )
    else:
        unpadded_seqlens = seqlens

    is_peak = torch.zeros_like(signal, dtype=torch.bool)
    is_peak[..., 1:-1] = (signal[..., 1:-1] > signal[..., :-2]) & (
        signal[..., 1:-1] > signal[..., 2:]
    )

    seq_idx = torch.arange(seqlen, device=signal.device)
    no_peak_mask = seq_idx >= (unpadded_seqlens.unsqueeze(1) - 1)
    is_peak.masked_fill_(no_peak_mask, False)

    peaks_row_indices, peaks_col_indices = torch.where(is_peak)
    peak_heights = signal[peaks_row_indices, peaks_col_indices]

    if peaks_row_indices.numel() == 0:
        empty_peaks = torch.tensor([], dtype=torch.long, device=signal.device)
        empty_proms = torch.tensor([], dtype=torch.float32, device=signal.device)
        return [(empty_peaks, empty_proms) for _ in range(bsz)]

    left_min, right_min = compute_contours(
        signal, unpadded_seqlens, peaks_row_indices, peaks_col_indices, peak_heights
    )

    contour_height = torch.maximum(left_min, right_min)
    prominences = peak_heights - contour_height

    valid = prominences > prominence
    peaks_row_indices = peaks_row_indices[valid]
    peaks_col_indices = peaks_col_indices[valid]
    prominences = prominences[valid]

    output = []
    for b in range(bsz):
        mask = peaks_row_indices == b
        output.append((peaks_col_indices[mask], prominences[mask]))

    return output
