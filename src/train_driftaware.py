"""Drift-aware LightGCN 지속학습."""

from __future__ import annotations

import random
import time
from collections import defaultdict
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from torch.utils.tensorboard import SummaryWriter

from src.data.preprocess import InteractionSplits, build_continual_dataset
from src.models.lightgcn import LightGCNConfig
from src.models.lightgcn_driftaware import LightGCNDriftAware
from src.utils.drift import (
    compute_edge_drift_scores,
    compute_edge_weights,
    validate_drift_scores,
)
from src.utils.evaluation import evaluate_ranking


@dataclass
class DriftAwareTrainingConfig:
    data_root: Path = Path("data")
    num_tasks: int = 5 
    implicit_threshold: int = 1
    dataset: str = "100k"

    embedding_dim: int = 64
    num_layers: int = 3

    learning_rate: float = 1e-3
    weight_decay: float = 1e-4
    batch_size: int = 2048
    num_negatives: int = 1
    epochs: int = 1000
    early_stopping_patience: int = 50

    lambda_drift: float = 10.0 # 기본은 <- 0.5
    
    
    beta_ema: float = 0.7
    min_weight: float = 0.3
    norm_threshold: float = 1e-3
    warmup_epochs: int = 2
    enable_drift: bool = True

    device: Optional[str] = None
    topk_metrics: Tuple[int, ...] = (5, 10, 20)
    eval_batch_size: int = 1024

    seed: int = 2025
    log_dir: Path = Path("runs/DriftAware_LightGCN")
    time_block_portions: Tuple[float, ...] = (6.0, 1.0, 1.0, 1.0, 1.0)
    initial_block_split: Tuple[float, float, float] = (5.0, 0.5, 0.5)
    future_eval_split: Tuple[float, float, float] = (0.0, 1.0, 1.0)
    base_split_ratio: Tuple[float, float, float] = (0.5, 0.05, 0.05)
    subsequent_split_ratio: Tuple[float, float, float] = (0.8, 0.1, 0.1)


def set_random_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


class BPRDataset(Dataset):
    def __init__(
        self,
        interactions: torch.LongTensor,
        num_items: int,
        num_negatives: int,
        user_histories: Dict[int, set[int]],
        seed: int,
    ) -> None:
        self.interactions = interactions
        self.num_items = num_items
        self.num_negatives = num_negatives
        self.user_histories = user_histories
        self.rng = np.random.default_rng(seed)

    def __len__(self) -> int:
        return self.interactions.shape[0]

    def __getitem__(self, idx: int) -> Tuple[int, int, torch.LongTensor]:
        user = int(self.interactions[idx, 0].item())
        pos_item = int(self.interactions[idx, 1].item())

        negatives = []
        positives = self.user_histories.get(user, set())
        for _ in range(self.num_negatives):
            neg = self.rng.integers(low=0, high=self.num_items)
            while neg in positives:
                neg = self.rng.integers(low=0, high=self.num_items)
            negatives.append(int(neg))

        return user, pos_item, torch.tensor(negatives, dtype=torch.long)


def build_sparse_adjacency(
    num_users: int,
    num_items: int,
    interactions: torch.LongTensor,
    device: torch.device,
) -> torch.sparse.FloatTensor:
    interactions = interactions.to(device)
    num_nodes = num_users + num_items

    rows = torch.cat([interactions[:, 0], interactions[:, 1] + num_users])
    cols = torch.cat([interactions[:, 1] + num_users, interactions[:, 0]])
    values = torch.ones(rows.size(0), device=device)

    adjacency = torch.sparse_coo_tensor(
        torch.stack([rows, cols]),
        values,
        (num_nodes, num_nodes),
        device=device,
    ).coalesce()

    row_idx, col_idx = adjacency.indices()
    edge_values = adjacency.values()

    degree = torch.zeros(num_nodes, device=device)
    degree.index_add_(0, row_idx, edge_values)
    deg_inv_sqrt = torch.pow(degree, -0.5)
    deg_inv_sqrt[torch.isinf(deg_inv_sqrt)] = 0.0

    normalized_values = edge_values * deg_inv_sqrt[row_idx] * deg_inv_sqrt[col_idx]

    return torch.sparse_coo_tensor(
        adjacency.indices(),
        normalized_values,
        (num_nodes, num_nodes),
        device=device,
    ).coalesce()


def prepare_dataloader(
    interactions: torch.LongTensor,
    num_items: int,
    batch_size: int,
    num_negatives: int,
    user_histories: Dict[int, set[int]],
    seed: int,
) -> DataLoader:
    dataset = BPRDataset(
        interactions=interactions,
        num_items=num_items,
        num_negatives=num_negatives,
        user_histories=user_histories,
        seed=seed,
    )

    generator = torch.Generator().manual_seed(seed)

    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=True,
        drop_last=False,
        generator=generator,
    )


def bpr_loss(user_emb: torch.Tensor, pos_emb: torch.Tensor, neg_emb: torch.Tensor) -> torch.Tensor:
    pos_score = torch.sum(user_emb * pos_emb, dim=-1)
    neg_score = torch.sum(user_emb.unsqueeze(1) * neg_emb, dim=-1)
    loss = -torch.log(torch.sigmoid(pos_score.unsqueeze(1) - neg_score)).mean()
    return loss


def clone_history(history: Dict[int, set[int]]) -> Dict[int, set[int]]:
    return {user: set(items) for user, items in history.items()}


def merge_history(
    base_history: Dict[int, set[int]],
    interactions: Iterable[Tuple[int, int]],
) -> Dict[int, set[int]]:
    history = clone_history(base_history)
    for user, item in interactions:
        history.setdefault(user, set()).add(item)
    return history


def metrics_to_string(metrics: Dict[str, Dict[int, float]]) -> str:
    parts = []
    metric_order = ['recall', 'ndcg']
    for metric_name in metric_order:
        if metric_name in metrics:
            scores = metrics[metric_name]
            for k, score in sorted(scores.items()):
                parts.append(f"{metric_name}@{k}: {score:.5f}")
    return ", ".join(parts)


def align_edge_weights_with_adjacency(
    adjacency: torch.sparse.FloatTensor,
    interactions_current_task: torch.LongTensor,
    edge_weights_current_task: torch.Tensor,
    num_users: int,
) -> torch.Tensor:
    """Builds a weight vector that aligns with the cumulative adjacency matrix.

    Sets a default weight of 1.0 for old edges and applies calculated
    drift-based weights for new edges from the current task.
    """
    device = adjacency.device
    # 1. Create a lookup for new edge weights
    new_edge_to_weight: Dict[Tuple[int, int], float] = {}

    # Ensure tensors are on the correct device
    interactions_current_task = interactions_current_task.to(device)
    edge_weights_current_task = edge_weights_current_task.to(device)

    user_ids = interactions_current_task[:, 0].cpu().tolist()
    item_ids = interactions_current_task[:, 1].cpu().tolist()
    weights = edge_weights_current_task.cpu().tolist()

    for user, item, weight in zip(user_ids, item_ids, weights):
        # Add weights for both directions of the edge
        new_edge_to_weight[(user, item + num_users)] = weight
        new_edge_to_weight[(item + num_users, user)] = weight

    # 2. Initialize all weights to 1.0 (for old edges)
    edge_weights_full = torch.ones_like(adjacency.values())

    # 3. Iterate through the adjacency matrix edges and update weights for new ones
    adj_indices = adjacency.indices().t().cpu().tolist()
    for i, (row, col) in enumerate(adj_indices):
        edge = (row, col)
        if edge in new_edge_to_weight:
            edge_weights_full[i] = new_edge_to_weight[edge]

    return edge_weights_full.to(device)


def compute_task_drift(
    model: LightGCNDriftAware,
    adjacency: torch.sparse.FloatTensor,
    interactions: torch.LongTensor,
    prev_user_embeddings: Optional[torch.Tensor],
    prev_item_embeddings: Optional[torch.Tensor],
    drift_memory: Dict[Tuple[int, int], float],
    config: DriftAwareTrainingConfig,
    num_users: int,
    num_items: int,
    *, 
    need_weights: bool,
    update_memory: bool,
) -> Tuple[Optional[torch.Tensor], Optional[Dict[str, float]]]:
    if (
        prev_user_embeddings is None
        or prev_item_embeddings is None
        or interactions.numel() == 0
    ):
        return None, None

    with torch.no_grad():
        curr_user_emb = model.user_embedding.weight.detach()
        curr_item_emb = model.item_embedding.weight.detach()

        edge_index = interactions.t()
        drift_scores = compute_edge_drift_scores(
            prev_user_embeddings,
            curr_user_emb,
            prev_item_embeddings,
            curr_item_emb,
            edge_index,
            norm_threshold=config.norm_threshold,
        )
        drift_stats = validate_drift_scores(drift_scores)

        smoothed_scores = drift_scores.clone()
        edge_users = edge_index[0].cpu().tolist()
        edge_items = edge_index[1].cpu().tolist()

        for i, pair in enumerate(zip(edge_users, edge_items)):
            prev_val = drift_memory.get(pair)
            current_val = float(drift_scores[i].item())
            if prev_val is None:
                smoothed = current_val
            else:
                smoothed = (1 - config.beta_ema) * current_val + config.beta_ema * prev_val
            smoothed_scores[i] = smoothed
            if update_memory:
                drift_memory[pair] = smoothed

        if not need_weights:
            return None, drift_stats

        edge_weights_pos = compute_edge_weights(
            smoothed_scores,
            lambda_=config.lambda_drift,
            min_weight=config.min_weight,
        ).to(adjacency.device)

        edge_weights_full = align_edge_weights_with_adjacency(
            adjacency=adjacency,
            interactions_current_task=interactions,
            edge_weights_current_task=edge_weights_pos,
            num_users=num_users,
        )

        return edge_weights_full, drift_stats


def run_drift_aware_training(config: DriftAwareTrainingConfig) -> None:
    set_random_seed(config.seed)

    dataset = build_continual_dataset(
        root=config.data_root,
        num_tasks=config.num_tasks,
        implicit_threshold=config.implicit_threshold,
        dataset=config.dataset,
        time_block_portions=config.time_block_portions,
        initial_block_split=config.initial_block_split,
        future_eval_split=config.future_eval_split,
    )

    device = torch.device(config.device or ("cuda" if torch.cuda.is_available() else "cpu"))

    num_users = len(dataset.user_mapping)
    num_items = len(dataset.item_mapping)

    num_total_tasks = len(dataset.train_blocks)

    model = LightGCNDriftAware(
        LightGCNConfig(
            num_users=num_users,
            num_items=num_items,
            embedding_dim=config.embedding_dim,
            num_layers=config.num_layers,
        )
    ).to(device)
    model_state = {k: v.detach().clone() for k, v in model.state_dict().items()}

    prev_user_embeddings: Optional[torch.Tensor] = model.user_embedding.weight.detach().clone()
    prev_item_embeddings: Optional[torch.Tensor] = model.item_embedding.weight.detach().clone()
    drift_memory: Dict[Tuple[int, int], float] = {}

    cumulative_history: Dict[int, set[int]] = defaultdict(set)
    seen_users: set[int] = set()
    seen_items: set[int] = set()
    cumulative_train_pairs: List[Tuple[int, int]] = []
    task_results = []

    log_dir = config.log_dir / f"seed_{config.seed}"
    log_dir.mkdir(parents=True, exist_ok=True)
    writer = SummaryWriter(log_dir=str(log_dir))

    global_epoch = 0
    total_start_time = time.time()

    for task_idx in range(num_total_tasks):
        train_block = dataset.train_blocks[task_idx]
        eval_split = dataset.eval_splits[task_idx]
        history_block = dataset.history_blocks[task_idx]

        if train_block.empty:
            continue

        task_start_time = time.time()

        print("\n" + "=" * 80)
        print(f"Task {task_idx + 1}/{num_total_tasks} | Started at {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        print("=" * 80)
        print(
            f"Data: Train={len(train_block)}, Val={len(eval_split.val)}, Test={len(eval_split.test)}"
        )

        # 이전 Task에서 학습된 모델 가중치를 불러와 Fine-tuning 준비
        model.load_state_dict(model_state)

        # --- 데이터 준비 ---
        # BPR Loss 계산 및 드리프트 측정에 사용할 현재 Task의 학습 데이터
        current_train_array = train_block[["user_id", "item_id"]].values
        current_train_tensor = torch.tensor(current_train_array, dtype=torch.long, device=device)
        current_train_pairs = [(int(u), int(i)) for u, i in current_train_array]

        # GNN 전파를 위한 그래프 구조는 과거의 모든 상호작용을 포함 (누적)
        cumulative_train_pairs.extend(current_train_pairs)
        cumulative_train_tensor = torch.tensor(cumulative_train_pairs, dtype=torch.long).to(device)
        adjacency = build_sparse_adjacency(num_users, num_items, cumulative_train_tensor, device)

        # BPR 학습을 위한 데이터로더는 **현재 Task의 새로운 상호작용만** 사용
        history_for_loader = merge_history(cumulative_history, [])
        train_loader = prepare_dataloader(
            interactions=current_train_tensor, # 학습 대상은 새로운 인터랙션
            num_items=num_items,
            batch_size=config.batch_size,
            num_negatives=config.num_negatives,
            user_histories=history_for_loader,
            seed=config.seed + task_idx,
        )

        # 평가 시에는 현재 Task까지의 모든 상호작용을 본 것으로 간주
        history_for_eval = merge_history(cumulative_history, current_train_pairs)

        drift_logged = False

        edge_weights_full: Optional[torch.Tensor] = None
        drift_stats = None
        drift_ready = False
        drift_attempted = False

        optimizer = torch.optim.Adam(
            model.parameters(),
            lr=config.learning_rate,
            weight_decay=config.weight_decay,
        )

        best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        best_metric = -float("inf") if not eval_split.val.empty else None
        best_loss = float("inf")
        best_val_metrics: Optional[Dict[str, Dict[int, float]]] = None
        best_edge_weights: Optional[torch.Tensor] = None
        patience = 0

        for epoch in range(config.epochs):
            if (
                config.enable_drift
                and task_idx > 0
                and not drift_attempted
                and epoch >= config.warmup_epochs
            ):
                edge_weights_full, drift_stats = compute_task_drift(
                    model=model,
                    adjacency=adjacency,
                    interactions=current_train_tensor,
                    prev_user_embeddings=prev_user_embeddings,
                    prev_item_embeddings=prev_item_embeddings,
                    drift_memory=drift_memory,
                    config=config,
                    num_users=num_users,
                    num_items=num_items,
                    need_weights=True,
                    update_memory=False,
                )
                drift_attempted = True
                drift_ready = edge_weights_full is not None

            model.train()
            epoch_loss = 0.0

            for batch in train_loader:
                user, pos_item, neg_items = batch
                user = user.to(device)
                pos_item = pos_item.to(device)
                neg_items = neg_items.to(device)

                optimizer.zero_grad()

                user_emb, pos_emb = model(
                    norm_adjacency=adjacency,
                    edge_weights=edge_weights_full if drift_ready else None,
                    user_indices=user,
                    item_indices=pos_item,
                )

                neg_emb = model.item_embedding(neg_items)
                loss = bpr_loss(user_emb, pos_emb, neg_emb)
                loss.backward()
                optimizer.step()

                epoch_loss += loss.item()

            epoch_loss /= max(len(train_loader), 1)
            writer.add_scalar(
                f"task_{task_idx + 1}/train_loss",
                epoch_loss,
                global_epoch,
            )

            if (epoch + 1) % 10 == 0 or epoch == 0:
                elapsed = (time.time() - task_start_time) / 60
                drift_status = "✓ DRIFT" if drift_ready else "○ BASELINE"
                if drift_ready and drift_stats is not None and not drift_logged:
                    print(
                        "    Drift stats: "
                        f"min={drift_stats['min']:.3f}, max={drift_stats['max']:.3f}, "
                        f"mean={drift_stats['mean']:.3f}"
                    )
                    drift_logged = True
                print(
                    f"  [Task {task_idx+1}] Epoch {epoch+1:3d}/{config.epochs} | "
                    f"Loss: {epoch_loss:.4f} | Elapsed: {elapsed:.2f}min | {drift_status}"
                )

            improved = False
            if eval_split.val.empty:
                if epoch_loss < best_loss:
                    best_loss = epoch_loss
                    best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
                    best_val_metrics = {}
                    best_edge_weights = (
                        edge_weights_full.detach().clone() if edge_weights_full is not None else None
                    )
                    patience = 0
                    improved = True
            else:
                model.eval()
                val_metrics = evaluate_ranking(
                    model=model,
                    norm_adjacency=adjacency,
                    user_ids=eval_split.val["user_id"].to_numpy(),
                    ground_truth_items=eval_split.val["item_id"].to_numpy(),
                    observed_history=history_for_eval,
                    num_items=num_items,
                    k_values=list(config.topk_metrics),
                    edge_weights=edge_weights_full,
                    device=device,
                    batch_size=config.eval_batch_size,
                )
                target_k = config.topk_metrics[-1]
                metric_value = val_metrics["ndcg"].get(target_k, 0.0)
                for metric_name, scores in val_metrics.items():
                    for k, value in scores.items():
                        writer.add_scalar(
                            f"task_{task_idx + 1}/val_{metric_name}@{k}",
                            value,
                            global_epoch,
                        )
                if metric_value > best_metric:
                    best_metric = metric_value
                    best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
                    best_val_metrics = {k: v.copy() for k, v in val_metrics.items()}
                    best_edge_weights = (
                        edge_weights_full.detach().clone() if edge_weights_full is not None else None
                    )
                    patience = 0
                    improved = True

            if not improved:
                patience += 1

            if patience >= config.early_stopping_patience:
                print(f"  Early stopping at epoch {epoch + 1}")
                break

            global_epoch += 1

        model.load_state_dict(best_state)
        model_state = {k: v.detach().clone() for k, v in model.state_dict().items()}

        with torch.no_grad():
            curr_user_embeddings = model.user_embedding.weight.detach().clone()
            curr_item_embeddings = model.item_embedding.weight.detach().clone()

        if config.enable_drift:
            compute_task_drift(
                model=model,
                adjacency=adjacency,
                interactions=current_train_tensor,
                prev_user_embeddings=prev_user_embeddings,
                prev_item_embeddings=prev_item_embeddings,
                drift_memory=drift_memory,
                config=config,
                num_users=num_users,
                num_items=num_items,
                need_weights=False,
                update_memory=True,
            )

        prev_user_embeddings = curr_user_embeddings
        prev_item_embeddings = curr_item_embeddings

        model.eval()

        history_for_eval = clone_history(cumulative_history)
        for user, item in current_train_pairs:
            history_for_eval.setdefault(user, set()).add(item)

        test_history_for_eval = clone_history(history_for_eval)

        test_results = {}
        if not eval_split.test.empty:
            test_results = evaluate_ranking(
                model=model,
                norm_adjacency=adjacency,
                user_ids=eval_split.test["user_id"].to_numpy(),
                ground_truth_items=eval_split.test["item_id"].to_numpy(),
                observed_history=test_history_for_eval,
                num_items=num_items,
                k_values=list(config.topk_metrics),
                edge_weights=best_edge_weights,
                device=device,
                batch_size=config.eval_batch_size,
            )

            print(f"\n✓ Task {task_idx + 1} Completed")
            task_duration = (time.time() - task_start_time) / 60
            print(f"  Duration: {task_duration:.2f} minutes")

        task_results.append(
            {
                "task": task_idx + 1,
                "val": best_val_metrics if best_val_metrics is not None else {},
                "test": test_results,
            }
        )

        # No forgetting evaluation; only current metrics are recorded.

        for user, item in current_train_pairs: # 이미 올바르게 수정됨
            cumulative_history[user].add(item)

    writer.flush()
    writer.close()

    total_duration = time.time() - total_start_time
    hours, remainder = divmod(total_duration, 3600)
    minutes, seconds = divmod(remainder, 60)

    print("\n" + "=" * 80)
    print("ALL TASKS COMPLETED")
    print(
        "Total Duration: {0:.2f} hours ({1:.0f}h {2:.0f}m {3:.0f}s)".format(
            total_duration / 3600.0, hours, minutes, seconds
        )
    )
    print("=" * 80)

    print("\n=== Summary ===")
    for result in task_results:
        test_metrics = result.get("test") or {}
        test_str = metrics_to_string(test_metrics) if test_metrics else ""
        print(f"Task {result['task']}: test={test_str}")

    return {
        "tasks": task_results,
        "total_duration": total_duration,
    }


def main() -> None:
    """스크립트 실행을 위한 메인 함수."""
    import argparse

    parser = argparse.ArgumentParser(description="Drift-aware LightGCN 학습 및 평가")
    parser.add_argument("--dataset", default="1m", choices=["100k", "1m", "10m"], help="MovieLens 데이터셋 선택")
    parser.add_argument(
        "--warmup-epochs",
        type=int,
        default=DriftAwareTrainingConfig.warmup_epochs,
        help="드리프트 가중치 계산 전 선행 학습 에폭 수",
    )
    parser.add_argument(
        "--lambda-drift",
        type=float,
        default=DriftAwareTrainingConfig.lambda_drift,
        help="드리프트 가중치 계산을 위한 람다 값",
    )
    args = parser.parse_args()

    config = DriftAwareTrainingConfig(
        dataset=args.dataset,
        warmup_epochs=args.warmup_epochs,
        lambda_drift=args.lambda_drift,
    )
    run_drift_aware_training(config)


if __name__ == "__main__":
    main().add_argument(
        "--warmup-epochs",
        type=int,
        default=DriftAwareTrainingConfig.warmup_epochs,
        help="드리프트 가중치 계산 전 선행 학습 에폭 수",
    )
    parser.add_argument(
        "--lambda-drift",
        type=float,
        default=DriftAwareTrainingConfig.lambda_drift,
        help="드리프트 가중치 계산을 위한 람다 값",
    )
    args = parser.parse_args()

    config = DriftAwareTrainingConfig(
        dataset=args.dataset,
        warmup_epochs=args.warmup_epochs,
        lambda_drift=args.lambda_drift,
    )
    run_drift_aware_training(config)


if __name__ == "__main__":
    main()