"""Edge-level drift score 계산 유틸리티."""

from __future__ import annotations

from typing import Dict, Optional

import torch
import torch.nn.functional as F


def compute_embedding_delta(
    embeddings_prev: torch.Tensor,
    embeddings_curr: torch.Tensor,
) -> torch.Tensor:
    """Compute embedding delta Δe = e^(t) - e^(t-1)."""

    if embeddings_prev.shape != embeddings_curr.shape:
        raise ValueError(
            "Embedding tensors must have the same shape: "
            f"prev={embeddings_prev.shape}, curr={embeddings_curr.shape}"
        )

    return embeddings_curr - embeddings_prev


def compute_edge_drift_scores(
    user_embeddings_prev: torch.Tensor,
    user_embeddings_curr: torch.Tensor,
    item_embeddings_prev: torch.Tensor,
    item_embeddings_curr: torch.Tensor,
    edge_index: torch.LongTensor,
    epsilon: float = 1e-8,
    norm_threshold: float = 1e-6,
) -> torch.Tensor:
    """Edge-level drift scores d_ui = 1 - cos(Δe_u, Δe_i).

    Norm-based masking is applied so that nearly unchanged embeddings
    (||Δe|| < norm_threshold) are treated as stable (drift=0).
    """

    if user_embeddings_prev.shape[1] != user_embeddings_curr.shape[1]:
        raise ValueError("User embedding dimensions must match between prev and curr")
    if item_embeddings_prev.shape[1] != item_embeddings_curr.shape[1]:
        raise ValueError("Item embedding dimensions must match between prev and curr")

    delta_user = compute_embedding_delta(user_embeddings_prev, user_embeddings_curr)
    delta_item = compute_embedding_delta(item_embeddings_prev, item_embeddings_curr)

    user_indices = edge_index[0]
    item_indices = edge_index[1]

    if (user_indices < 0).any() or (user_indices >= delta_user.shape[0]).any():
        raise ValueError("User indices out of range")
    if (item_indices < 0).any() or (item_indices >= delta_item.shape[0]).any():
        raise ValueError("Item indices out of range")

    delta_u_edges = delta_user[user_indices]
    delta_i_edges = delta_item[item_indices]

    cos_sim = F.cosine_similarity(delta_u_edges, delta_i_edges, dim=1, eps=epsilon)
    drift_scores = 1.0 - cos_sim

    if norm_threshold > 0:
        norm_u = delta_u_edges.norm(dim=1)
        norm_i = delta_i_edges.norm(dim=1)
        stable_mask = (norm_u < norm_threshold) | (norm_i < norm_threshold)
    else:
        stable_mask = torch.zeros(drift_scores.shape, dtype=torch.bool, device=drift_scores.device)

    if stable_mask.any():
        drift_scores = drift_scores.clone()
        drift_scores[stable_mask] = 0.0

    return torch.clamp(drift_scores, min=0.0, max=2.0)



def apply_ema_smoothing(
    drift_scores_curr: torch.Tensor,
    drift_scores_prev: Optional[torch.Tensor],
    beta: float = 0.9,
) -> torch.Tensor:
    """EMA smoothing: d̃^(t) = β · d^(t) + (1-β) · d̃^(t-1)."""

    if drift_scores_prev is None:
        return drift_scores_curr.clone()
    if drift_scores_curr.shape != drift_scores_prev.shape:
        raise ValueError(
            f"Shape mismatch: curr={drift_scores_curr.shape}, prev={drift_scores_prev.shape}"
        )

    return beta * drift_scores_curr + (1 - beta) * drift_scores_prev


def compute_edge_weights(
    drift_scores: torch.Tensor,
    lambda_: float = 1.0,
    min_weight: float = 0.2,
    max_weight: float = 1.0,
) -> torch.Tensor:
    """Convert drift scores to edge weights via w = exp(-λ · d)."""

    if lambda_ <= 0:
        raise ValueError("lambda must be positive")
    if not (0.0 <= min_weight <= max_weight <= 1.0):
        raise ValueError(
            f"Invalid weight range: min_weight={min_weight}, max_weight={max_weight}"
        )

    weights = torch.exp(-lambda_ * drift_scores)
    return torch.clamp(weights, min=min_weight, max=max_weight)


def validate_drift_scores(drift_scores: torch.Tensor) -> Dict[str, float]:
    """Return summary statistics of drift scores for debugging."""

    stats = {
        "min": float(drift_scores.min().item()),
        "max": float(drift_scores.max().item()),
        "mean": float(drift_scores.mean().item()),
        "std": float(drift_scores.std().item()),
        "percentage_stable": float((drift_scores < 0.5).sum().item() / drift_scores.numel() * 100),
        "percentage_unstable": float((drift_scores > 1.5).sum().item() / drift_scores.numel() * 100),
    }
    return stats
