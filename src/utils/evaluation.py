"""LightGCN 베이스라인의 평가 로직."""

from __future__ import annotations

from typing import Dict, Iterable, List, Optional

import numpy as np
import torch

from src.utils.metrics import ndcg_at_k, recall_at_k


def sample_negative_items(
    user_id: int,
    num_items: int,
    observed_items: Iterable[int],
    num_samples: int,
    rng: np.random.Generator,
) -> np.ndarray:
    """사용자가 보지 않은 아이템에서 네거티브 후보 샘플."""

    observed_set = set(observed_items)
    candidates = [i for i in range(num_items) if i not in observed_set]
    if len(candidates) <= num_samples:
        return np.array(candidates, dtype=np.int64)
    return rng.choice(candidates, size=num_samples, replace=False)


def evaluate_ranking(
    model,
    norm_adjacency: torch.sparse.FloatTensor,
    user_ids: np.ndarray,
    ground_truth_items: np.ndarray,
    observed_history: Dict[int, set],
    num_items: int,
    k_values: List[int],
    num_sampled_negatives: int = 99,
    device: Optional[torch.device] = None,
    rng: Optional[np.random.Generator] = None,
) -> Dict[str, Dict[int, float]]:
    """샘플드 네거티브 기반 Top-K 평가."""

    if rng is None:
        rng = np.random.default_rng(2025)

    device = device or next(model.parameters()).device

    recalls = {k: [] for k in k_values}
    ndcgs = {k: [] for k in k_values}

    with torch.no_grad():
        user_embeddings, item_embeddings = model.get_user_item_embeddings(norm_adjacency)

    for user, gt in zip(user_ids, ground_truth_items):
        negatives = sample_negative_items(
            user_id=int(user),
            num_items=num_items,
            observed_items=observed_history.get(int(user), set()),
            num_samples=num_sampled_negatives,
            rng=rng,
        )

        candidates = np.concatenate([[gt], negatives]) if negatives.size else np.array([gt])
        item_tensor = torch.tensor(candidates, dtype=torch.long, device=device)

        with torch.no_grad():
            user_emb = user_embeddings[int(user)]
            item_emb = item_embeddings[item_tensor]
            scores = torch.matmul(item_emb, user_emb).cpu().numpy()

        ranked_items = candidates[np.argsort(scores)[::-1]]

        for k in k_values:
            recalls[k].append(recall_at_k(ranked_items, int(gt), k))
            ndcgs[k].append(ndcg_at_k(ranked_items, int(gt), k))

    return {
        "recall": {k: float(np.mean(recalls[k])) if recalls[k] else 0.0 for k in k_values},
        "ndcg": {k: float(np.mean(ndcgs[k])) if ndcgs[k] else 0.0 for k in k_values},
    }
