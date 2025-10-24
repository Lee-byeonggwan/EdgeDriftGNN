"""추천 평가 지표 계산 유틸."""

from __future__ import annotations

import numpy as np


def recall_at_k(ranked: np.ndarray, ground_truth: int, k: int) -> float:
    """Ranking 내에서 정답 아이템이 Top-K에 존재하는지 여부."""

    return 1.0 if ground_truth in ranked[:k] else 0.0


def ndcg_at_k(ranked: np.ndarray, ground_truth: int, k: int) -> float:
    """Top-K 내 NDCG."""

    hits = np.where(ranked == ground_truth)[0]
    if hits.size == 0:
        return 0.0

    rank = hits[0]
    if rank >= k:
        return 0.0

    return 1.0 / np.log2(rank + 2)
