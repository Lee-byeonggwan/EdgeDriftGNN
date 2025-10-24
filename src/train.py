"""LightGCN 지속학습 베이스라인 학습 및 평가."""

from __future__ import annotations

import random
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, Optional, Tuple

import numpy as np
import pandas as pd
import torch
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
    implicit_threshold: int = 4
    dataset: str = "100k"
    embedding_dim: int = 64
    num_layers: int = 3
    learning_rate: float = 1e-3
    weight_decay: float = 1e-4
    batch_size: int = 2048
    num_negatives: int = 1
    epochs: int = 100
    early_stopping_patience: int = 50
    device: Optional[str] = None
    topk_metrics: Tuple[int, ...] = (10, 20)
    seed: int = 2025
    log_dir: Path = Path("runs/LightGCN_baseline")
    eval_num_negatives: int = 99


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
    loss = -torch.log(torch.sigmoid(pos_score.unsqueeze(1) - neg_score)).mean()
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
    for metric_name, scores in metrics.items():
        formatted_scores = ", ".join(
            f"{k}: {score:.5f}" for k, score in sorted(scores.items())
        )
        parts.append(f"{metric_name}{{{formatted_scores}}}")
    return "; ".join(parts)


def run_training(config: TrainingConfig) -> None:
    """LightGCN 베이스라인 학습 및 평가 루프."""

    set_random_seed(config.seed)

    dataset = build_continual_dataset(
        root=config.data_root,
        num_tasks=config.num_tasks,
        implicit_threshold=config.implicit_threshold,
        dataset=config.dataset,
    )

    device = torch.device(config.device or ("cuda" if torch.cuda.is_available() else "cpu"))

    num_users = len(dataset.user_mapping)
    num_items = len(dataset.item_mapping)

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
    seen_task_tests: list[Dict[str, np.ndarray]] = []
    task_results = []
    seen_users: set[int] = set()
    seen_items: set[int] = set()

    log_dir = config.log_dir / f"seed_{config.seed}"
    log_dir.mkdir(parents=True, exist_ok=True)
    writer = SummaryWriter(log_dir=str(log_dir))

    global_epoch = 0
    total_start_time = time.time()

    for task_idx, splits in enumerate(dataset.splits):
        if splits.train.empty:
            continue

        task_start_time = time.time()
        timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        train_size = len(splits.train)
        val_size = len(splits.val)
        test_size = len(splits.test)

        print("\n" + "=" * 80)
        print(f"Task {task_idx + 1}/{config.num_tasks} | Started at {timestamp}")
        print("=" * 80)
        print(f"Data: Train={train_size}, Val={val_size}, Test={test_size}")


        model.load_state_dict(model_state)

        current_task_users = set(int(u) for u in dataset.tasks[task_idx]["user_id"].unique())
        current_task_items = set(int(i) for i in dataset.tasks[task_idx]["item_id"].unique())
        new_user_ids = sorted(current_task_users - seen_users)
        new_item_ids = sorted(current_task_items - seen_items)
        if new_user_ids:
            user_idx_tensor = torch.tensor(new_user_ids, dtype=torch.long, device=model.user_embedding.weight.device)
            torch.nn.init.normal_(model.user_embedding.weight.data[user_idx_tensor], mean=0.0, std=0.01)
        if new_item_ids:
            item_idx_tensor = torch.tensor(new_item_ids, dtype=torch.long, device=model.item_embedding.weight.device)
            torch.nn.init.normal_(model.item_embedding.weight.data[item_idx_tensor], mean=0.0, std=0.01)
        seen_users.update(current_task_users)
        seen_items.update(current_task_items)

        current_train_array = splits.train[["user_id", "item_id"]].values
        train_tensor_cpu = torch.tensor(current_train_array, dtype=torch.long)
        adjacency = build_sparse_adjacency(num_users, num_items, train_tensor_cpu.to(device), device)

        current_train_pairs = [(int(u), int(i)) for u, i in current_train_array]
        current_history = defaultdict(set)
        for u, i in current_train_pairs:
            current_history[u].add(i)

        train_loader = prepare_dataloader(
            interactions=train_tensor_cpu,
            num_items=num_items,
            batch_size=config.batch_size,
            num_negatives=config.num_negatives,
            user_histories=current_history,
            seed=config.seed + task_idx,
        )

        history_for_eval = clone_history(cumulative_history)
        for u, i in current_train_pairs:
            history_for_eval.setdefault(u, set()).add(i)

        optimizer = torch.optim.Adam(
            model.parameters(),
            lr=config.learning_rate,
            weight_decay=config.weight_decay,
        )

        best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        best_metric = -float("inf") if not splits.val.empty else None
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
            if splits.val.empty:
                if epoch_loss < best_loss:
                    best_loss = epoch_loss
                    best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
                    patience = 0
                    improved = True
            else:
                model.eval()
                eval_rng = np.random.default_rng(config.seed + task_idx)
                val_metrics = evaluate_ranking(
                    model=model,
                    norm_adjacency=adjacency,
                    user_ids=splits.val["user_id"].to_numpy(),
                    ground_truth_items=splits.val["item_id"].to_numpy(),
                    observed_history=history_for_eval,
                    num_items=num_items,
                    k_values=list(config.topk_metrics),
                    num_sampled_negatives=config.eval_num_negatives,
                    device=device,
                    rng=eval_rng,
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
        eval_rng = np.random.default_rng(config.seed + task_idx)

        val_results = {}
        if not splits.val.empty:
            val_results = evaluate_ranking(
                model=model,
                norm_adjacency=adjacency,
                user_ids=splits.val["user_id"].to_numpy(),
                ground_truth_items=splits.val["item_id"].to_numpy(),
                observed_history=history_for_eval,
                num_items=num_items,
                k_values=list(config.topk_metrics),
                num_sampled_negatives=config.eval_num_negatives,
                device=device,
                rng=eval_rng,
            )
            print(f"Validation metrics: {metrics_to_string(val_results)}")

        test_history_for_eval = clone_history(history_for_eval)
        if not splits.val.empty:
            for user, item in zip(splits.val["user_id"], splits.val["item_id"]):
                test_history_for_eval.setdefault(int(user), set()).add(int(item))
        test_results = {}
        if not splits.test.empty:
            eval_rng = np.random.default_rng(config.seed + task_idx + 1)
            test_results = evaluate_ranking(
                model=model,
                norm_adjacency=adjacency,
                user_ids=splits.test["user_id"].to_numpy(),
                ground_truth_items=splits.test["item_id"].to_numpy(),
                observed_history=test_history_for_eval,
                num_items=num_items,
                k_values=list(config.topk_metrics),
                num_sampled_negatives=config.eval_num_negatives,
                device=device,
                rng=eval_rng,
            )
            print(f"Test metrics: {metrics_to_string(test_results)}")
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
        val_recall20 = val_results.get("recall", {}).get(20, float("nan"))
        val_ndcg20 = val_results.get("ndcg", {}).get(20, float("nan"))
        test_recall20 = test_results.get("recall", {}).get(20, float("nan"))
        test_ndcg20 = test_results.get("ndcg", {}).get(20, float("nan"))

        print(f"\n✓ Task {task_idx + 1} Completed")
        print(
            "  Duration: {0:.2f} minutes ({1:.0f}h {2:.0f}m {3:.0f}s)".format(
                task_duration / 60.0, hours, minutes, seconds
            )
        )
        if not splits.val.empty:
            print(
                "  Validation Recall@20: {0:.5f} | NDCG@20: {1:.5f}".format(
                    val_recall20, val_ndcg20
                )
            )
        if not splits.test.empty:
            print(
                "  Test Recall@20: {0:.5f} | NDCG@20: {1:.5f}".format(
                    test_recall20, test_ndcg20
                )
            )

        task_results.append(
            {
                "task": task_idx + 1,
                "val": val_results,
                "test": test_results,
            }
        )

        if not splits.test.empty:
            seen_task_tests.append(
                {
                    "task": task_idx + 1,
                    "user_ids": splits.test["user_id"].to_numpy(),
                    "items": splits.test["item_id"].to_numpy(),
                }
            )

        full_task_pairs = list(zip(dataset.tasks[task_idx]["user_id"], dataset.tasks[task_idx]["item_id"]))
        for user, item in full_task_pairs:
            cumulative_history[user].add(item)

        forgetting_results = {}
        for past in seen_task_tests:
            eval_rng = np.random.default_rng(config.seed + task_idx + past["task"])
            metrics = evaluate_ranking(
                model=model,
                norm_adjacency=adjacency,
                user_ids=past["user_ids"],
                ground_truth_items=past["items"],
                observed_history=cumulative_history,
                num_items=num_items,
                k_values=list(config.topk_metrics),
                num_sampled_negatives=config.eval_num_negatives,
                device=device,
                rng=eval_rng,
            )
            forgetting_results[past["task"]] = metrics
            for metric_name, scores in metrics.items():
                for k, value in scores.items():
                    writer.add_scalar(
                        f"forgetting/task_{past['task']}/{metric_name}@{k}",
                        value,
                        global_epoch,
                    )

        if forgetting_results:
            formatted_forgetting = ", ".join(
                f"Task {task}: {metrics_to_string(metrics)}"
                for task, metrics in sorted(forgetting_results.items())
            )
            print(f"Historical test metrics: {formatted_forgetting}")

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
        val_str = metrics_to_string(result['val']) if result['val'] else '{}'
        test_str = metrics_to_string(result['test']) if result['test'] else '{}'
        print(f"Task {result['task']}: val={val_str} test={test_str}")


if __name__ == "__main__":
    run_training(TrainingConfig())
