"""LightGCN 모델의 평가 로직."""

from __future__ import annotations

from collections import defaultdict
from typing import Dict, List, Optional

import numpy as np
import torch

from src.utils.metrics import ndcg_at_k, recall_at_k


def evaluate_ranking(
    model,
    norm_adjacency: torch.sparse.FloatTensor,
    user_ids: np.ndarray,
    ground_truth_items: np.ndarray,
    observed_history: Dict[int, set],
    num_items: int,
    k_values: List[int],
    device: Optional[torch.device] = None,
    edge_weights: Optional[torch.Tensor] = None,
    batch_size: int = 1024,
) -> Dict[str, Dict[int, float]]:
    """전체 아이템 대상 Top-K 평가 (Full Ranking)."""
    device = device or next(model.parameters()).device
    model.eval()

    recalls_per_k = {k: [] for k in k_values}
    ndcgs_per_k = {k: [] for k in k_values}

    edge_weights_device = None
    if edge_weights is not None:
        edge_weights_device = edge_weights.to(norm_adjacency.device)

    with torch.no_grad():
        user_embeddings_all, item_embeddings_all = model.get_user_item_embeddings(
            norm_adjacency,
            edge_weights=edge_weights_device,
        )

    user_to_ground_truth: Dict[int, List[int]] = defaultdict(list)
    for user, gt_item in zip(user_ids, ground_truth_items):
        user_to_ground_truth[int(user)].append(int(gt_item))

    unique_eval_users = sorted(user_to_ground_truth.keys())

    # 메모리 효율성을 위한 배치 처리
    for i in range(0, len(unique_eval_users), batch_size):
        batch_user_ids = unique_eval_users[i : i + batch_size]
        
        with torch.no_grad():
            batch_user_emb = user_embeddings_all[batch_user_ids]
            # 배치 유저와 전체 아이템 간의 점수 계산
            batch_scores = torch.matmul(batch_user_emb, item_embeddings_all.t())

        for j, user_id in enumerate(batch_user_ids):
            user_scores = batch_scores[j]

            # 학습 시 관찰된 아이템은 추천 대상에서 제외
            if user_id in observed_history:
                seen_items = list(observed_history[user_id])
                user_scores[seen_items] = -np.inf

            # 가장 높은 점수를 받은 K개 아이템 추출
            top_k_max = max(k_values)
            _, ranked_indices = torch.topk(user_scores, k=top_k_max)
            ranked_items = ranked_indices.cpu().numpy()

            gt_set = set(user_to_ground_truth[user_id])

            # 지표 계산
            for k in k_values:
                recalls_per_k[k].append(recall_at_k(ranked_items, gt_set, k))
                ndcgs_per_k[k].append(ndcg_at_k(ranked_items, gt_set, k))

    return {
        "recall": {
            k: float(np.mean(recalls_per_k[k])) if recalls_per_k[k] else 0.0
            for k in k_values
        },
        "ndcg": {
            k: float(np.mean(ndcgs_per_k[k])) if ndcgs_per_k[k] else 0.0
            for k in k_values
        },
    }
