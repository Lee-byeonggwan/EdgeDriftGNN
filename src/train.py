"""LightGCN 지속학습 베이스라인 학습 및 평가."""

from __future__ import annotations

import random
import argparse
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from torch.utils.tensorboard import SummaryWriter
import time
from datetime import datetime

from src.data.preprocess import InteractionSplits, build_continual_dataset
from src.models.lightgcn import LightGCN, LightGCNConfig
from src.utils.evaluation import evaluate_ranking


@dataclass
class TrainingConfig:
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
    device: Optional[str] = None
    topk_metrics: Tuple[int, ...] = (5, 10, 20)
    seed: int = 2025
    log_dir: Path = Path("runs/LightGCN_baseline")
    eval_batch_size: int = 1024
    time_block_portions: Tuple[float, ...] = (6.0, 1.0, 1.0, 1.0, 1.0)
    initial_block_split: Tuple[float, float, float] = (5.0, 0.5, 0.5)
    future_eval_split: Tuple[float, float, float] = (0.0, 1.0, 1.0)


def set_random_seed(seed: int) -> None:
    """Python, NumPy, PyTorch 시드를 고정한다."""

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


class BPRDataset(Dataset):
    """BPR 학습을 위한 사용자-아이템-네거티브 샘플러."""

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
    """LightGCN용 정규화된 희소 adjacency 행렬을 생성한다."""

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
    """누적 상호작용을 기반으로 BPR 학습 데이터로더 구성."""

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
    """BPR pairwise 손실."""

    pos_score = torch.sum(user_emb * pos_emb, dim=-1)
    neg_score = torch.sum(user_emb.unsqueeze(1) * neg_emb, dim=-1)
    loss = -F.logsigmoid(pos_score.unsqueeze(1) - neg_score).mean()
    return loss

def clone_history(history: Dict[int, set[int]]) -> Dict[int, set[int]]:
    """히스토리 딕셔너리 깊은 복사."""

    return {user: set(items) for user, items in history.items()}

def merge_history(
    base_history: Dict[int, set[int]],
    interactions: Iterable[Tuple[int, int]],
) -> Dict[int, set[int]]:
    """기존 히스토리에 새로운 상호작용을 추가한 복사본을 반환."""

    history = clone_history(base_history)
    for user, item in interactions:
        history.setdefault(user, set()).add(item)
    return history

def metrics_to_string(metrics: Dict[str, Dict[int, float]]) -> str:
    """지표 딕셔너리를 소수점 5자리로 포맷한 문자열로 변환한다."""
    parts = []
    metric_order = ['recall', 'ndcg']
    for metric_name in metric_order:
        if metric_name in metrics:
            scores = metrics[metric_name]
            for k, score in sorted(scores.items()):
                parts.append(f"{metric_name}@{k}: {score:.5f}")
    return ", ".join(parts)

def run_training(config: TrainingConfig) -> None:
    """LightGCN 베이스라인 학습 및 평가 루프."""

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

    model = LightGCN(
        LightGCNConfig(
            num_users=num_users,
            num_items=num_items,
            embedding_dim=config.embedding_dim,
            num_layers=config.num_layers,
        )
    ).to(device)
    model_state = {k: v.detach().clone() for k, v in model.state_dict().items()}

    cumulative_history: Dict[int, set[int]] = defaultdict(set)
    task_results = []
    seen_users: set[int] = set()
    seen_items: set[int] = set()
    cumulative_train_pairs: List[Tuple[int, int]] = []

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
        timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        train_size = len(train_block)
        val_size = len(eval_split.val)
        test_size = len(eval_split.test)

        print("\n" + "=" * 80)
        print(f"Task {task_idx + 1}/{num_total_tasks} | Started at {timestamp}")
        print("=" * 80)
        print(f"Data: Train={train_size}, Val={val_size}, Test={test_size}")


        # 이전 Task에서 학습된 모델 가중치를 불러와 Fine-tuning 준비
        model.load_state_dict(model_state)

        # --- 데이터 준비 ---
        # BPR Loss 계산에 사용할 현재 Task의 학습 데이터
        current_train_array = train_block[["user_id", "item_id"]].values
        current_train_tensor = torch.tensor(current_train_array, dtype=torch.long, device=device)
        current_train_pairs = [(int(u), int(i)) for u, i in current_train_array]

        # GNN 전파를 위한 그래프 구조는 과거의 모든 상호작용을 포함 (누적)
        # 이는 새로운 상호작용이 없더라도 기존 사용자와 아이템의 임베딩을 업데이트할 수 있게 함
        cumulative_train_pairs.extend(current_train_pairs)
        cumulative_train_tensor = torch.tensor(cumulative_train_pairs, dtype=torch.long).to(device)
        adjacency = build_sparse_adjacency(num_users, num_items, cumulative_train_tensor, device)

        # BPR 학습을 위한 데이터로더는 **현재 Task의 새로운 상호작용만** 사용
        # 단, 네거티브 샘플링 시에는 과거의 모든 상호작용을 고려해야 하므로 cumulative_history를 사용
        history_for_loader = merge_history(cumulative_history, [])
        train_loader = prepare_dataloader(
            interactions=current_train_tensor,  # 학습 대상은 새로운 인터랙션
            num_items=num_items,
            batch_size=config.batch_size,
            num_negatives=config.num_negatives,
            user_histories=history_for_loader,
            seed=config.seed + task_idx,
        )

        # 평가 시에는 현재 Task까지의 모든 상호작용을 본 것으로 간주
        history_for_eval = merge_history(cumulative_history, current_train_pairs)

        optimizer = torch.optim.Adam(
            model.parameters(),
            lr=config.learning_rate,
            weight_decay=config.weight_decay,
        )

        best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        best_metric = -float("inf") if not eval_split.val.empty else None
        best_loss = float("inf")
        patience = 0

        for epoch in range(config.epochs):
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

            if epoch == 0 or (epoch + 1) % 10 == 0:
                elapsed_min = (time.time() - task_start_time) / 60.0
                print(
                    f"  [Task {task_idx + 1}] Epoch {epoch + 1:3d}/{config.epochs} | "
                    f"Loss: {epoch_loss:.4f} | Elapsed: {elapsed_min:.2f} min"
                )

            improved = False
            if eval_split.val.empty:
                if epoch_loss < best_loss:
                    best_loss = epoch_loss
                    best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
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
                    patience = 0
                    improved = True

            if not improved:
                patience += 1

            if patience >= config.early_stopping_patience:
                print(f"Early stopping at epoch {epoch + 1}")
                break

            global_epoch += 1

        model.load_state_dict(best_state)
        model_state = {k: v.detach().clone() for k, v in model.state_dict().items()}

        model.eval()

        val_results = {}
        if not eval_split.val.empty:
            val_results = evaluate_ranking(
                model=model,
                norm_adjacency=adjacency,
                user_ids=eval_split.val["user_id"].to_numpy(),
                ground_truth_items=eval_split.val["item_id"].to_numpy(),
                observed_history=history_for_eval,
                num_items=num_items,
                k_values=list(config.topk_metrics),
                device=device,
                batch_size=config.eval_batch_size,
            )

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
                device=device,
                batch_size=config.eval_batch_size,
            )
            for metric_name, scores in test_results.items():
                for k, value in scores.items():
                    writer.add_scalar(
                        f"task_{task_idx + 1}/test_{metric_name}@{k}",
                        value,
                        global_epoch,
                    )

        task_duration = time.time() - task_start_time
        hours, remainder = divmod(task_duration, 3600)
        minutes, seconds = divmod(remainder, 60)

        print(f"\n✓ Task {task_idx + 1} Completed")
        print(
            "  Duration: {0:.2f} minutes ({1:.0f}h {2:.0f}m {3:.0f}s)".format(
                task_duration / 60.0, hours, minutes, seconds
            )
        )

        task_results.append(
            {
                "task": task_idx + 1,
                "val": val_results,
                "test": test_results,
            }
        )

        for user, item in current_train_pairs:
            cumulative_history[user].add(item)

    total_duration = time.time() - total_start_time
    total_hours, total_remainder = divmod(total_duration, 3600)
    total_minutes, total_seconds = divmod(total_remainder, 60)

    print("\n" + "=" * 80)
    print("ALL TASKS COMPLETED")
    print("Total Duration: {0:.2f} hours ({1:.0f}h {2:.0f}m {3:.0f}s)".format(
        total_duration / 3600.0, total_hours, total_minutes, total_seconds
    ))
    print("=" * 80)

    writer.flush()
    writer.close()

    print("\n=== Summary ===")
    for result in task_results:
        test_metrics = result.get("test") or {}
        test_str = metrics_to_string(test_metrics) if test_metrics else ""
        print(f"Task {result['task']}: test={test_str}")


def main():
    """스크립트 실행을 위한 메인 함수."""
    parser = argparse.ArgumentParser(description="LightGCN 베이스라인 학습 및 평가")
    parser.add_argument("--dataset", default="100k", choices=["100k", "1m"], help="MovieLens 데이터셋 선택")
    args = parser.parse_args()

    run_training(TrainingConfig(dataset=args.dataset))

if __name__ == "__main__":
    main()
