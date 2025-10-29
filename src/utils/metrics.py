"""추천 평가 지표 계산 유틸."""

from __future__ import annotations

import numpy as np


def recall_at_k(ranked: np.ndarray, ground_truth_items: set[int], k: int) -> float:
    """Top-K 추천 리스트에 포함된 정답 아이템의 비율 (Recall)."""
    if not ground_truth_items:
        return 0.0
    
    predicted_set = set(ranked[:k])
    hits = len(ground_truth_items.intersection(predicted_set))
    return hits / len(ground_truth_items)

def dcg_at_k(relevance: np.ndarray, k: int) -> float:
    """Discounted Cumulative Gain at K."""
    relevance = np.asarray(relevance, dtype=float)[:k]
    if relevance.size == 0:
        return 0.0
    discounts = np.log2(np.arange(2, relevance.size + 2))
    return np.sum(relevance / discounts)


def ndcg_at_k(ranked: np.ndarray, ground_truth_items: set[int], k: int) -> float:
    """Normalized Discounted Cumulative Gain at K."""
    if not ground_truth_items:
        return 0.0

    relevance = np.array([1.0 if item in ground_truth_items else 0.0 for item in ranked[:k]])
    dcg = dcg_at_k(relevance, k)
    ideal_relevance = np.ones(min(k, len(ground_truth_items)))
    idcg = dcg_at_k(ideal_relevance, min(k, len(ground_truth_items)))
    return dcg / idcg if idcg > 0 else 0.0
