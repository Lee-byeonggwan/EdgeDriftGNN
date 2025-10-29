"""Drift-aware LightGCN for continual recommendation."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple

import torch
from torch import nn

from src.models.lightgcn import LightGCN, LightGCNConfig


class LightGCNDriftAware(LightGCN):
    """LightGCN with optional edge-level drift weighting."""

    def __init__(self, config: LightGCNConfig) -> None:
        super().__init__(config)
        self.config = config

    def forward(
        self,
        norm_adjacency: torch.sparse.FloatTensor,
        edge_weights: Optional[torch.Tensor] = None,
        user_indices: Optional[torch.LongTensor] = None,
        item_indices: Optional[torch.LongTensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        if edge_weights is not None:
            weighted_adjacency = self._apply_edge_weights(norm_adjacency, edge_weights)
        else:
            weighted_adjacency = norm_adjacency

        all_embeddings = torch.cat(
            [self.user_embedding.weight, self.item_embedding.weight], dim=0
        )

        embeddings = [all_embeddings]
        for _ in range(self.config.num_layers):
            all_embeddings = torch.sparse.mm(weighted_adjacency, all_embeddings)
            embeddings.append(all_embeddings)

        final_embeddings = torch.stack(embeddings, dim=0).mean(dim=0)
        user_embeddings = final_embeddings[: self.config.num_users]
        item_embeddings = final_embeddings[self.config.num_users :]

        if user_indices is not None:
            user_embeddings = user_embeddings[user_indices]
        if item_indices is not None:
            item_embeddings = item_embeddings[item_indices]

        return user_embeddings, item_embeddings

    def _apply_edge_weights(
        self,
        norm_adjacency: torch.sparse.FloatTensor,
        edge_weights: torch.Tensor,
    ) -> torch.sparse.FloatTensor:
        indices = norm_adjacency.indices()
        values = norm_adjacency.values()

        if values.shape[0] != edge_weights.shape[0]:
            raise ValueError(
                f"Edge count mismatch: adjacency has {values.shape[0]} edges, "
                f"but edge_weights has {edge_weights.shape[0]} values"
            )

        weighted_values = values * edge_weights

        weighted_adjacency = torch.sparse_coo_tensor(
            indices,
            weighted_values,
            norm_adjacency.size(),
            device=norm_adjacency.device,
        ).coalesce()

        return weighted_adjacency

    def get_embeddings(
        self,
        norm_adjacency: torch.sparse.FloatTensor,
        edge_weights: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        return self.forward(norm_adjacency, edge_weights=edge_weights)

    def get_user_item_embeddings(
        self,
        norm_adjacency: torch.sparse.FloatTensor,
        edge_weights: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        return self.forward(norm_adjacency, edge_weights=edge_weights)


@dataclass
class DriftAwareLightGCNConfig(LightGCNConfig):
    lambda_drift: float = 1.0
    beta_ema: float = 0.9
    min_weight: float = 0.2
    warmup_epochs: int = 2
