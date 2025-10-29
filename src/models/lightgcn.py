"""LightGCN 베이스라인 모델."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple

import torch
from torch import nn


@dataclass
class LightGCNConfig:
    num_users: int
    num_items: int
    embedding_dim: int = 64
    num_layers: int = 3


class LightGCN(nn.Module):
    """추천용 LightGCN 모델 기본 구현."""

    def __init__(self, config: LightGCNConfig) -> None:
        super().__init__()
        self.config = config
        self.user_embedding = nn.Embedding(config.num_users, config.embedding_dim)
        self.item_embedding = nn.Embedding(config.num_items, config.embedding_dim)
        self.reset_parameters()

    def reset_parameters(self) -> None:
        nn.init.xavier_uniform_(self.user_embedding.weight)
        nn.init.xavier_uniform_(self.item_embedding.weight)

    def forward(
        self,
        norm_adjacency: torch.sparse.FloatTensor,
        user_indices: Optional[torch.LongTensor] = None,
        item_indices: Optional[torch.LongTensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """정규화된 adjacency로 LightGCN 메시지 패싱을 수행한다."""

        all_embeddings = torch.cat(
            [self.user_embedding.weight, self.item_embedding.weight], dim=0
        )

        embeddings = [all_embeddings]
        for _ in range(self.config.num_layers):
            all_embeddings = torch.sparse.mm(norm_adjacency, all_embeddings)
            embeddings.append(all_embeddings)

        final_embeddings = torch.stack(embeddings, dim=0).mean(dim=0)
        user_embeddings = final_embeddings[: self.config.num_users]
        item_embeddings = final_embeddings[self.config.num_users :]

        if user_indices is not None:
            user_embeddings = user_embeddings[user_indices]
        if item_indices is not None:
            item_embeddings = item_embeddings[item_indices]

        return user_embeddings, item_embeddings

    def get_user_item_embeddings(
        self,
        norm_adjacency: torch.sparse.FloatTensor,
        edge_weights: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """전체 사용자/아이템 임베딩을 반환한다."""

        if edge_weights is not None:
            raise ValueError("Base LightGCN does not support edge weights.")

        return self.forward(norm_adjacency)
