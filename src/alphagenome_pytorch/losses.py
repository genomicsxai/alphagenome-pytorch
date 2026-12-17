"""
Losses for AlphaGenome PyTorch.

Ported from alphagenome_research.model.losses (JAX implementation).
"""

import math
from typing import Dict, Optional, Tuple

import torch
import torch.nn.functional as F
from torch import Tensor


MULTINOMIAL_SEGMENT_BP = 2**17


def _smallest_divisor_at_least(n: int, lower: int) -> int:
    """Return the smallest divisor of ``n`` that is at least ``lower``."""
    best = n
    for d in range(1, math.isqrt(n) + 1):
        if n % d == 0:
            if d >= lower and d < best:
                best = d
            pair = n // d
            if pair >= lower and pair < best:
                best = pair
    return best


def _compute_multinomial_resolution(
    seq_len: int,
    num_segments: int | None = None,
    min_segment_size: int | None = None,
    res: int = 1,
) -> int:
    """Compute positions per segment for multinomial loss.

    Args:
        seq_len: Total sequence length (number of positions at this resolution).
        num_segments: Fixed number of segments, or ``None`` (default) for
            alphagenome_research's rule: segments of ``2**17 // res``
            positions (131072 bp), so the segment count grows with length.
        min_segment_size: Minimum positions per segment (optional).
        res: Track resolution in bp (only used when ``num_segments`` is None).

    Returns:
        Resolution (positions per segment). Always divides ``seq_len``.
    """
    if seq_len <= 0 or res <= 0:
        raise ValueError("Sequence length and resolution must be positive")
    if num_segments is not None and num_segments <= 0:
        raise ValueError("num_segments must be positive")
    if min_segment_size is not None and min_segment_size <= 0:
        raise ValueError("min_segment_size must be positive")
    if num_segments is None:
        # alphagenome_research GenomeTracksHead._compute_loss:
        # multinomial_resolution = 2**17 // resolution.
        resolution = min(seq_len, max(1, MULTINOMIAL_SEGMENT_BP // res))
    else:
        if num_segments <= seq_len and seq_len % num_segments:
            raise ValueError(f"{num_segments} segments cannot evenly divide {seq_len} output bins")
        resolution = max(1, seq_len // num_segments)

    if min_segment_size is not None:
        resolution = min(seq_len, max(resolution, min_segment_size))
        if seq_len % resolution:
            # Honor the requested minimum rather than shrinking via gcd (which
            # can collapse to 1-bin segments with zero positional loss).
            resolution = _smallest_divisor_at_least(seq_len, resolution)
    elif seq_len % resolution:
        # The loss reshapes into equal segments; fall back to the greatest common
        # divisor that tiles the sequence.
        resolution = math.gcd(seq_len, resolution)

    return resolution


def _safe_masked_mean(
    x: Tensor,
    mask: Optional[Tensor] = None,
) -> Tensor:
    """Safe mean that handles completely masked arrays.
    
    Args:
        x: Input tensor of any shape.
        mask: Boolean mask tensor, broadcastable to x.shape.
        
    Returns:
        Scalar tensor with the masked mean.
    """
    if mask is None:
        masked = x
        mask = torch.ones_like(x)
    else:
        # Broadcast mask to compute correct mean
        mask = mask.expand_as(x).float()
        masked = x * mask
    
    return masked.sum() / torch.clamp(mask.sum(), min=1.0)


def poisson_loss(
    *,
    y_true: Tensor,
    y_pred: Tensor,
    mask: Tensor,
) -> Tensor:
    """Poisson loss.
    
    Args:
        y_true: Target values.
        y_pred: Model predictions.
        mask: Boolean mask tensor.
        
    Returns:
        Scalar loss value.
    """
    y_true = y_true.abs().float()
    y_pred = y_pred.float()
    y_pred_logits = torch.log(y_pred + 1e-7)
    
    # Subtract the minimum value such that loss is zero at optimal prediction
    min_value = y_true - y_true * torch.log(y_true + 1e-7)
    loss = (y_pred - y_true * y_pred_logits) - min_value
    
    return _safe_masked_mean(loss, mask)


def multinomial_loss(
    *,
    y_true: Tensor,
    y_pred: Tensor,
    mask: Tensor,
    multinomial_resolution: int | None = None,
    resolution: int = 1,
    num_segments: int | None = None,
    min_segment_size: int | None = None,
    positional_weight: float,
    count_weight: float = 1.0,
    channels_last: bool = True,
) -> Dict[str, Tensor]:
    """Returns sum of multinomial losses and Poisson loss on total count.
    
    Args:
        y_true: Target values with shape (..., S, C) if channels_last else (..., C, S).
        y_pred: Model predictions with shape (..., S, C) if channels_last else (..., C, S).
        mask: Boolean mask with shape (..., 1, C) if channels_last else (..., C, 1).
        multinomial_resolution: Explicit window in bins, overriding the bp default.
        resolution: Base pairs per output bin.
        num_segments: Optional segment count instead of 131072 bp windows.
        min_segment_size: Optional lower bound in output bins before tiling.
        positional_weight: Weight of the positional loss.
        count_weight: Weight of the count (Poisson) loss. Default 1.0.
        channels_last: If True, assumes (..., S, C). If False, assumes (..., C, S).

    Returns:
        Dictionary with:
            - 'loss': Combined loss
            - 'loss_total': Poisson loss on total counts
            - 'loss_positional': Positional (multinomial) loss
            - 'max_sum_preds': Maximum sum of predictions
            - 'max_preds': Maximum prediction value
            - 'max_targets': Maximum target value
    """
    assert y_true.shape == y_pred.shape, f"{y_true.shape=} != {y_pred.shape=}"
    
    # Normalize to channels-last for a single implementation path.
    if channels_last:
        if mask.shape[-2] != 1:
            raise ValueError(
                f"For channels_last=True, expected mask shape (..., 1, C), got {mask.shape}."
            )
    else:
        if mask.shape[-1] != 1:
            raise ValueError(
                f"For channels_last=False, expected mask shape (..., C, 1), got {mask.shape}."
            )
        y_true = y_true.transpose(-1, -2).contiguous()
        y_pred = y_pred.transpose(-1, -2).contiguous()
        mask = mask.transpose(-1, -2).contiguous()
    
    seq_len = y_pred.shape[-2]
    if multinomial_resolution is None:
        multinomial_resolution = _compute_multinomial_resolution(
            seq_len, num_segments, min_segment_size, res=resolution
        )
    elif num_segments is not None or min_segment_size is not None or multinomial_resolution <= 0:
        raise ValueError("Explicit multinomial_resolution must be positive and used alone")
    if seq_len % multinomial_resolution != 0:
        raise ValueError(
            f'{seq_len=} must be divisible by {multinomial_resolution=}.'
        )
    
    num_segments = seq_len // multinomial_resolution
    
    # Remove the masked out bins from the totals sum
    mask_float = mask.float()
    y_true = torch.clamp(y_true, min=0) * mask_float
    y_pred = y_pred * mask_float
    
    # Split sequence into n sub-sequences of size multinomial_resolution
    # Shape: (..., S, C) -> (..., num_segments, multinomial_resolution, C)
    batch_dims = y_true.shape[:-2]
    channels = y_true.shape[-1]
    
    y_true = y_true.reshape(*batch_dims, num_segments, multinomial_resolution, channels)
    y_pred = y_pred.reshape(*batch_dims, num_segments, multinomial_resolution, channels)
    
    # Sum over the resolution dimension to get totals per segment
    # Accummulate in float32
    total_pred = y_pred.sum(dim=-2, keepdim=True, dtype=torch.float32)  # (..., n, 1, C)
    total_true = y_true.sum(dim=-2, keepdim=True, dtype=torch.float32)  # (..., n, 1, C)
    
    # Broadcast mask over segments
    mask_expanded = mask.unsqueeze(-2)  # (..., 1, 1, C)
    
    loss_total_count = poisson_loss(
        y_true=total_true,
        y_pred=total_pred,
        mask=mask_expanded,
    )
    
    # Normalize by resolution to keep loss magnitude invariant
    loss_total_count = loss_total_count / multinomial_resolution
    
    # Positional loss (cross-entropy style)
    prob_predictions = y_pred.float() / (total_pred + 1e-7)
    loss_positional = -y_true * torch.log(prob_predictions + 1e-7)
    loss_positional = _safe_masked_mean(loss_positional, mask=mask_expanded)
    
    return {
        'loss': count_weight * loss_total_count + positional_weight * loss_positional,
        'loss_total': loss_total_count,
        'loss_positional': loss_positional,
        'max_sum_preds': total_pred.max(),
        'max_preds': y_pred.max(),
        'max_targets': y_true.max().float(),
    }


def mse(
    y_pred: Tensor,
    y_true: Tensor,
    mask: Tensor,
) -> Tensor:
    """Mean squared error.
    
    Args:
        y_pred: Predictions.
        y_true: Targets.
        mask: Boolean mask.
        
    Returns:
        Scalar MSE loss.
    """
    return _safe_masked_mean(torch.square(y_pred - y_true), mask)


def cross_entropy_loss_from_logits(
    *,
    y_pred_logits: Tensor,
    y_true: Tensor,
    mask: Tensor,
    axis: int,
) -> Tensor:
    """Cross-entropy loss from logits.
    
    Args:
        y_pred_logits: Prediction logits.
        y_true: Target probabilities or one-hot.
        mask: Boolean mask.
        axis: Axis for softmax.
        
    Returns:
        Scalar loss.
    """
    log_softmax_preds = F.log_softmax(y_pred_logits.float(), dim=axis)
    loss = -(y_true.float() * log_softmax_preds).sum(dim=axis)
    mask_reduced = mask.any(dim=axis)
    return _safe_masked_mean(loss, mask_reduced)


def binary_crossentropy_from_logits(
    *,
    y_pred: Tensor,
    y_true: Tensor,
    mask: Tensor,
) -> Tensor:
    """Binary cross-entropy loss from sigmoid logits.
    
    Uses the numerically stable formulation.
    
    Args:
        y_pred: Prediction logits (pre-sigmoid).
        y_true: Binary targets.
        mask: Boolean mask.
        
    Returns:
        Scalar loss.
    """
    # Numerically stable BCE: max(x, 0) - x*y + log(1 + exp(-|x|))
    loss = (
        torch.clamp(y_pred, min=0)
        - y_pred * y_true
        + torch.log1p(torch.exp(-torch.abs(y_pred)))
    )
    return _safe_masked_mean(loss, mask)


def cross_entropy_loss(
    *,
    y_true: Tensor,
    y_pred: Tensor,
    mask: Tensor,
    axis: int,
    eps: float = 1e-7,
) -> Tensor:
    """Cross entropy loss on counts.

    Mirrors JAX ``alphagenome_research.model.losses.cross_entropy_loss``: eps
    is added to targets and predictions, both are normalized to ratios over
    the masked axis, and fully-masked reduction axes are skipped so they do
    not propagate NaNs from 0/0 normalization.

    Args:
        y_true: Target counts.
        y_pred: Predicted counts.
        mask: Boolean mask.
        axis: Axis for normalization.
        eps: Smoothing added to targets and predictions before normalizing.

    Returns:
        Scalar loss.
    """
    y_true = y_true.float() + eps
    y_pred = y_pred.float() + eps
    mask = mask.expand_as(y_true).bool()
    assert y_true.shape == y_pred.shape == mask.shape

    # For axes where every element is masked, set the mask to True so the
    # per-axis normalization does not divide by zero; we then drop those rows
    # from the final mean via `axis_mask`.
    axis_mask = mask.sum(dim=axis, keepdim=True) > 0
    safe_mask = torch.where(axis_mask, mask, torch.ones_like(mask))
    safe_mask_f = safe_mask.float()

    p_true = y_true / (y_true * safe_mask_f).sum(dim=axis, keepdim=True)
    p_pred = y_pred / (y_pred * safe_mask_f).sum(dim=axis, keepdim=True)
    log_loss = (-p_true * torch.log(p_pred) * safe_mask_f).sum(dim=axis)

    return _safe_masked_mean(log_loss, mask=axis_mask.squeeze(axis))


def gene_lfc_loss(
    *,
    predictions: Tensor,
    targets: Tensor,
    targets_mask: Optional[Tensor],
    gene_mask: Tensor,
    strand_channel_mask: Tensor,
    gene_cross_track_weight: float = 5.0,
) -> Tuple[Tensor, Dict[str, Tensor]]:
    """Cross-track gene-level loss (Decima-style).

    PyTorch port of upstream JAX `GenomeTracksHead._compute_cross_track_loss`
    (google-deepmind/alphagenome_research, commit fd44ed0). Aggregates
    predictions and targets within gene boundaries, length-normalizes per
    gene, then computes:
      - Poisson NLL on the per-gene total expression across active tracks.
      - Multinomial NLL on the cross-track (tissue) distribution per gene,
        weighted by `gene_cross_track_weight` (paper default 5.0).

    Strand-channel filtering is applied: positive-strand genes only see
    `+`/`.` tracks, negative-strand genes only see `-`/`.` tracks.

    Args:
        predictions: Scaled predictions, shape `[B, S, C]` (channels-last).
        targets: Scaled targets in model space, shape `[B, S, C]`.
        targets_mask: Optional `[B, 1, C]` boolean availability mask over
            tracks. If None, all tracks are treated as available.
        gene_mask: Boolean gene mask, shape `[B, S, 2, G]`. Axis 2 dim 0
            is positive-strand genes, dim 1 is negative-strand. The gene
            axis must be zero-padded to a fixed `G` for batchability.
        strand_channel_mask: Boolean track strand-compatibility mask,
            shape `[2, 1, C]`. Built from per-track strand metadata.
        gene_cross_track_weight: Inner multiplier on the multinomial term.

    Returns:
        (loss, aux) where aux carries `gene_loss_total_count` and
        `gene_loss_positional` for logging/diagnostics.
    """
    if gene_mask.dim() != 4:
        raise ValueError(
            f"gene_mask must have shape [B, S, 2, G]; got {tuple(gene_mask.shape)}"
        )

    gene_mask_f = gene_mask.float()

    # gene_length: [B, 2, G] (sum over S)
    gene_length = gene_mask_f.sum(dim=-3)
    safe_gene_length = gene_length.unsqueeze(-1).clamp(min=1.0)  # [B, 2, G, 1]

    # Aggregate within gene boundaries, length-normalized: [B, 2, G, C]
    y_true = torch.einsum('bsc,bszg->bzgc', targets.float(), gene_mask_f) / safe_gene_length
    y_pred = torch.einsum('bsc,bszg->bzgc', predictions.float(), gene_mask_f) / safe_gene_length

    batch_size, _, num_channels = predictions.shape

    # Reduce track availability mask over S: [B, 1, C]
    if targets_mask is not None:
        targets_mask_f = targets_mask.float().amax(dim=-2, keepdim=True)
    else:
        targets_mask_f = torch.ones(
            (batch_size, 1, num_channels), device=predictions.device
        )

    # Combined mask [B, 2, G, C]: gene present AND track available AND
    # strand-channel compatibility.
    gene_present = (gene_length > 0).unsqueeze(-1).float()  # [B, 2, G, 1]
    track_avail = targets_mask_f.view(batch_size, 1, 1, num_channels)
    combined_mask = gene_present * track_avail
    combined_mask = combined_mask * strand_channel_mask.float().unsqueeze(0)
    combined_mask = combined_mask.bool()
    combined_mask_f = combined_mask.float()

    # Poisson loss on per-gene totals (sum over channels weighted by combined_mask).
    total_pred = torch.einsum('bzgc,bzgc->bzg', y_pred, combined_mask_f).unsqueeze(-1)
    total_true = torch.einsum('bzgc,bzgc->bzg', y_true, combined_mask_f).unsqueeze(-1)

    loss_total_count = poisson_loss(
        y_true=total_true,
        y_pred=total_pred,
        mask=combined_mask.any(dim=-1, keepdim=True),
    )

    # Magnitude-invariance: divide by max number of active channels per gene.
    num_active = combined_mask_f.sum(dim=-1, keepdim=True)  # [B, 2, G, 1]
    loss_total_count = loss_total_count / num_active.max().clamp(min=1.0)

    # Multinomial NLL on cross-track distribution per gene.
    prob_predictions = y_pred / (total_pred + 1e-7)
    loss_positional = -y_true * torch.log(prob_predictions + 1e-7)
    loss_positional = _safe_masked_mean(loss_positional, combined_mask)

    loss = loss_total_count + gene_cross_track_weight * loss_positional
    aux = {
        'gene_loss_total_count': loss_total_count,
        'gene_loss_positional': loss_positional,
    }
    return loss, aux
