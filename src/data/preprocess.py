"""MovieLens-100K 전처리 파이프라인."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple, Optional

import numpy as np
import pandas as pd


@dataclass
class InteractionSplits:
    """단일 태스크에 대한 train/val/test 데이터프레임 모음."""

    train: pd.DataFrame
    val: pd.DataFrame
    test: pd.DataFrame


@dataclass
class ContinualDataset:
    """지속학습용 태스크 단위 상호작용 모음."""

    tasks: List[pd.DataFrame]
    splits: List[InteractionSplits]
    user_mapping: Dict[int, int]
    item_mapping: Dict[int, int]


def load_movielens_dataset(root: Path, dataset: str = "100k") -> pd.DataFrame:
    """MovieLens 데이터셋을 동적으로 로드한다."""

    dataset = dataset.lower()
    if dataset == "100k":
        data_path = root / "raw" / "ml-100k" / "u.data"
        sep = "	"
    elif dataset == "1m":
        data_path = root / "raw" / "ml-1m" / "ratings.dat"
        sep = "::"
    else:
        raise ValueError(f"Unknown MovieLens dataset: {dataset}")

    if not data_path.exists():
        raise FileNotFoundError(
            f"MovieLens-{dataset} 파일을 찾을 수 없습니다: {data_path}"
        )

    columns = ["user_id", "item_id", "rating", "timestamp"]
    df = pd.read_csv(data_path, sep=sep, names=columns, engine="python")
    return df


def load_movielens_100k(root: Path) -> pd.DataFrame:
    """MovieLens-100K raw 데이터를 DataFrame으로 읽어온다."""

    return load_movielens_dataset(root, dataset="100k")


def convert_to_implicit(df: pd.DataFrame, threshold: int = 4) -> pd.DataFrame:
    """명시적 평점을 임플리싯 피드백으로 변환한다."""

    implicit_df = df[df["rating"] >= threshold].copy()
    implicit_df["rating"] = 1
    return implicit_df


def deduplicate_latest(df: pd.DataFrame) -> pd.DataFrame:
    """사용자-아이템 쌍마다 최신 상호작용만 남긴다."""

    sorted_df = df.sort_values("timestamp")
    deduped = sorted_df.drop_duplicates(subset=["user_id", "item_id"], keep="last")
    return deduped.reset_index(drop=True)


def remap_ids(df: pd.DataFrame) -> Tuple[pd.DataFrame, Dict[int, int], Dict[int, int]]:
    """user/item ID를 0부터 시작하는 연속 정수로 리매핑한다."""

    df = df.copy()
    user_codes, user_uniques = pd.factorize(df["user_id"], sort=True)
    item_codes, item_uniques = pd.factorize(df["item_id"], sort=True)

    df["user_id"] = user_codes
    df["item_id"] = item_codes

    user_mapping = {int(orig): int(idx) for idx, orig in enumerate(user_uniques)}
    item_mapping = {int(orig): int(idx) for idx, orig in enumerate(item_uniques)}

    return df.reset_index(drop=True), user_mapping, item_mapping


def split_by_timestamp_quantiles(
    df: pd.DataFrame,
    num_tasks: int,
) -> List[pd.DataFrame]:
    """timestamp 분위수 기준으로 지속학습 태스크를 나눈다."""

    if num_tasks <= 0:
        raise ValueError("num_tasks는 양수여야 합니다.")

    df_sorted = df.sort_values("timestamp").reset_index(drop=True)
    splits = np.array_split(df_sorted, num_tasks)
    return [split.reset_index(drop=True) for split in splits if not split.empty]


def leave_last_split(task_df: pd.DataFrame) -> InteractionSplits:
    """유저별 leave-last 규칙에 따라 train/val/test를 분할한다."""

    user_groups = task_df.groupby("user_id", sort=False)
    train_frames: List[pd.DataFrame] = []
    val_frames: List[pd.DataFrame] = []
    test_frames: List[pd.DataFrame] = []

    for _, group in user_groups:
        sorted_group = group.sort_values("timestamp")
        if len(sorted_group) == 0:
            continue

        test_frames.append(sorted_group.tail(1))
        if len(sorted_group) >= 2:
            val_frames.append(sorted_group.tail(2).head(1))
        if len(sorted_group) > 2:
            train_frames.append(sorted_group.iloc[:-2])

    columns = task_df.columns
    train_df = (
        pd.concat(train_frames, ignore_index=True) if train_frames else pd.DataFrame(columns=columns)
    )
    val_df = pd.concat(val_frames, ignore_index=True) if val_frames else pd.DataFrame(columns=columns)
    test_df = pd.concat(test_frames, ignore_index=True) if test_frames else pd.DataFrame(columns=columns)

    return InteractionSplits(train=train_df, val=val_df, test=test_df)



def leave_last_split_cumulative(
    tasks: List[pd.DataFrame],
    current_task_idx: int,
) -> InteractionSplits:
    """누적 데이터 기준으로 유저별 leave-last split을 수행한다."""

    if not tasks:
        empty = pd.DataFrame(columns=["user_id", "item_id", "rating", "timestamp"])
        return InteractionSplits(train=empty, val=empty.copy(), test=empty.copy())

    cumulative_df = pd.concat(tasks[: current_task_idx + 1], ignore_index=True)
    cumulative_df = cumulative_df.sort_values("timestamp")

    current_task_df = tasks[current_task_idx]
    current_task_users = set(current_task_df["user_id"].unique())

    train_frames: List[pd.DataFrame] = []
    val_frames: List[pd.DataFrame] = []
    test_frames: List[pd.DataFrame] = []

    for user_id, group in cumulative_df.groupby("user_id", sort=False):
        sorted_group = group.sort_values("timestamp")

        if user_id not in current_task_users:
            train_frames.append(sorted_group)
            continue

        if len(sorted_group) >= 1:
            test_frames.append(sorted_group.tail(1))
        if len(sorted_group) >= 2:
            val_frames.append(sorted_group.tail(2).head(1))
        if len(sorted_group) > 2:
            train_frames.append(sorted_group.iloc[:-2])

    columns = cumulative_df.columns
    train_df = (
        pd.concat(train_frames, ignore_index=True)
        if train_frames
        else pd.DataFrame(columns=columns)
    )
    val_df = (
        pd.concat(val_frames, ignore_index=True)
        if val_frames
        else pd.DataFrame(columns=columns)
    )
    test_df = (
        pd.concat(test_frames, ignore_index=True)
        if test_frames
        else pd.DataFrame(columns=columns)
    )

    return InteractionSplits(train=train_df, val=val_df, test=test_df)


def build_continual_dataset(
    root: Path,
    num_tasks: int = 5,
    implicit_threshold: int = 4,
    dataset: str = "100k",
) -> ContinualDataset:
    """지속학습 실험에 필요한 전체 전처리를 수행한다."""

    raw_df = load_movielens_dataset(root, dataset=dataset)
    implicit_df = convert_to_implicit(raw_df, threshold=implicit_threshold)
    deduped_df = deduplicate_latest(implicit_df)
    remapped_df, user_mapping, item_mapping = remap_ids(deduped_df)
    tasks = split_by_timestamp_quantiles(remapped_df, num_tasks=num_tasks)
    splits = [leave_last_split(task_df) for task_df in tasks]

    return ContinualDataset(
        tasks=tasks,
        splits=splits,
        user_mapping=user_mapping,
        item_mapping=item_mapping,
    )



def build_continual_dataset_cumulative(
    root: Path,
    num_tasks: int = 5,
    implicit_threshold: int = 4,
    dataset: str = "100k",
) -> ContinualDataset:
    """누적 leave-last 전략을 적용한 지속학습 데이터셋을 생성한다."""

    raw_df = load_movielens_dataset(root, dataset=dataset)
    implicit_df = convert_to_implicit(raw_df, threshold=implicit_threshold)
    deduped_df = deduplicate_latest(implicit_df)
    remapped_df, user_mapping, item_mapping = remap_ids(deduped_df)
    tasks = split_by_timestamp_quantiles(remapped_df, num_tasks=num_tasks)

    splits = [leave_last_split_cumulative(tasks, idx) for idx in range(len(tasks))]

    return ContinualDataset(
        tasks=tasks,
        splits=splits,
        user_mapping=user_mapping,
        item_mapping=item_mapping,
    )



def print_task_statistics(dataset: ContinualDataset) -> None:
    """각 태스크의 데이터 분포를 출력한다."""

    print("\n" + "=" * 60)
    print("Task Statistics")
    print("=" * 60)

    for task_idx, (task_df, splits) in enumerate(zip(dataset.tasks, dataset.splits), start=1):
        print(f"\n[Task {task_idx}]")
        print(f"  Total interactions: {len(task_df)}")
        print(f"  Unique users: {task_df['user_id'].nunique()}")
        print(f"  Unique items: {task_df['item_id'].nunique()}")
        ts_min = task_df['timestamp'].min()
        ts_max = task_df['timestamp'].max()
        print(f"  Timestamp range: {ts_min} ~ {ts_max}")
        print(
            "  Train: {train} | Val: {val} | Test: {test}".format(
                train=len(splits.train),
                val=len(splits.val),
                test=len(splits.test),
            )
        )

        user_counts = task_df.groupby("user_id").size()
        avg_per_user = user_counts.mean() if not user_counts.empty else 0.0
        few_interactions = int((user_counts < 3).sum())
        print(f"  Avg interactions per user: {avg_per_user:.2f}")
        print(f"  Users with <3 interactions: {few_interactions}")


def validate_continual_dataset(dataset: ContinualDataset) -> None:
    """누적 leave-last split의 건전성을 검증한다."""

    print("\n" + "=" * 80)
    print("VALIDATION: Cumulative Split Integrity")
    print("=" * 80)

    cumulative_train: Optional[pd.DataFrame] = None

    for task_idx, (task_df, splits) in enumerate(zip(dataset.tasks, dataset.splits), start=1):
        print(f"\n[Task {task_idx}]")

        if cumulative_train is None:
            cumulative_train = splits.train.copy()
            print(f"  Train cumulative: {len(cumulative_train)} (initial)")
        else:
            prev_size = len(cumulative_train)
            cumulative_train = pd.concat([cumulative_train, splits.train], ignore_index=True)
            new_size = len(cumulative_train)
            print(f"  Train cumulative: {prev_size} → {new_size} (+{new_size - prev_size})")

        print(f"  Train: {len(splits.train)} | Val: {len(splits.val)} | Test: {len(splits.test)}")

        user_counts = task_df.groupby("user_id").size()
        avg_per_user = user_counts.mean() if not user_counts.empty else 0.0
        few_interactions = int((user_counts < 3).sum())
        print(f"  Avg interactions per user (task data): {avg_per_user:.2f}")
        print(f"  Users with <3 interactions (task data): {few_interactions}")

        if task_idx > 1:
            prev_max = dataset.tasks[task_idx - 2]["timestamp"].max()
            curr_min = task_df["timestamp"].min()
            if prev_max > curr_min:
                print("  ⚠️ WARNING: Timestamp overlap detected!")
            else:
                print(f"  ✓ Timestamp monotonic: {prev_max} < {curr_min}")

        if splits.val.empty:
            print("  ⚠️ Val is EMPTY!")
        if splits.test.empty:
            print("  ⚠️ Test is EMPTY!")

        if len(splits.train) < 100:
            print(f"  ⚠️ WARNING: Train data very small ({len(splits.train)})")


def validate_timestamp_continuity(dataset: ContinualDataset) -> None:
    """연속 태스크 사이의 timestamp 경계를 검증한다."""

    for task_idx in range(len(dataset.tasks) - 1):
        prev_max = dataset.tasks[task_idx]["timestamp"].max()
        curr_min = dataset.tasks[task_idx + 1]["timestamp"].min()

        if prev_max > curr_min:
            raise ValueError(
                f"Task {task_idx + 1} → {task_idx + 2}: Timestamp overlap detected ({prev_max} > {curr_min})"
            )
        elif prev_max == curr_min:
            print(f"✓ Task {task_idx + 1} → {task_idx + 2}: Boundary equal ({prev_max})")
        else:
            print(f"✓ Task {task_idx + 1} → {task_idx + 2}: Separated ({prev_max} < {curr_min})")
