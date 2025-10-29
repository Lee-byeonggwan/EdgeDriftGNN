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

    time_blocks: List[pd.DataFrame]
    train_blocks: List[pd.DataFrame]
    eval_splits: List[InteractionSplits]
    history_blocks: List[pd.DataFrame]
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


def convert_to_implicit(df: pd.DataFrame, threshold: int = 1) -> pd.DataFrame:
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


def _normalize_ratios(ratios: Tuple[float, float, float]) -> Tuple[float, float, float]:
    total = sum(ratios)
    if total <= 0:
        raise ValueError("분할 비율의 합은 양수여야 합니다.")
    return tuple(value / total for value in ratios)


def split_by_portions(
    df: pd.DataFrame,
    portions: List[float],
) -> List[pd.DataFrame]:
    """주어진 비율(portions)에 따라 timestamp 순으로 블록을 나눈다."""

    if not portions:
        raise ValueError("포션 리스트가 비어 있습니다.")
    portion_sum = sum(portions)
    if not np.isclose(portion_sum, 1.0, atol=1e-6):
        raise ValueError(
            f"포션의 합({portion_sum:.4f})이 1이 아닙니다. 기본 프로토콜과 맞도록 재설정하세요."
        )

    df_sorted = df.sort_values("timestamp").reset_index(drop=True)
    total = len(df_sorted)
    if total == 0:
        return [pd.DataFrame(columns=df.columns) for _ in portions]

    raw_counts = np.floor(np.array(portions) * total).astype(int)
    remainder = total - int(raw_counts.sum())
    for idx in range(remainder):
        raw_counts[idx % len(raw_counts)] += 1

    blocks: List[pd.DataFrame] = []
    start = 0
    for count in raw_counts:
        end = start + int(count)
        block = df_sorted.iloc[start:end].reset_index(drop=True)
        blocks.append(block)
        start = end

    return blocks


def split_block_by_ratios(
    block_df: pd.DataFrame,
    ratios: Tuple[float, float, float],
) -> InteractionSplits:
    """단일 블록을 주어진 비율로 train/val/test로 나눈다."""

    normalized = _normalize_ratios(ratios)
    train_ratio, val_ratio, test_ratio = normalized

    sorted_block = block_df.sort_values("timestamp").reset_index(drop=True)
    n_samples = len(sorted_block)

    train_end = int(np.floor(n_samples * train_ratio))
    val_end = train_end + int(np.floor(n_samples * val_ratio))

    train_df = sorted_block.iloc[:train_end]
    val_df = sorted_block.iloc[train_end:val_end]
    test_df = sorted_block.iloc[val_end:]

    columns = block_df.columns
    return InteractionSplits(
        train=train_df.reset_index(drop=True) if not train_df.empty else pd.DataFrame(columns=columns),
        val=val_df.reset_index(drop=True) if not val_df.empty else pd.DataFrame(columns=columns),
        test=test_df.reset_index(drop=True) if not test_df.empty else pd.DataFrame(columns=columns),
    )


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
    implicit_threshold: int = 1,
    dataset: str = "100k",
    time_block_portions: Tuple[float, ...] = (6.0, 1.0, 1.0, 1.0, 1.0),
    initial_block_split: Tuple[float, float, float] = (5.0, 0.5, 0.5),
    future_eval_split: Tuple[float, float, float] = (0.0, 1.0, 1.0),
) -> ContinualDataset:
    """6:1:1:1:1 블록 분할 및 (train block → 다음 block 50/50 eval) 프로토콜을 생성한다."""

    if num_tasks <= 0:
        raise ValueError("num_tasks는 양수여야 합니다.")
    if len(time_block_portions) != num_tasks:
        raise ValueError(
            f"time_block_portions 길이({len(time_block_portions)})와 num_tasks({num_tasks})가 다릅니다."
        )
    if len(time_block_portions) < 2:
        raise ValueError("최소 2개의 타임 블록이 필요합니다 (마지막 블록은 평가 전용).")

    raw_df = load_movielens_dataset(root, dataset=dataset)
    implicit_df = convert_to_implicit(raw_df, threshold=implicit_threshold)
    # deduped_df = deduplicate_latest(implicit_df)  # 전역 중복 제거는 시간에 따른 관계 변화 관찰을 방해하므로 제거

    # ID 리매핑을 전역으로 수행하는 대신, 시간 블록 분할 후 순차적으로 수행
    portion_sum = sum(time_block_portions)
    if portion_sum <= 0:
        raise ValueError("time_block_portions의 합은 양수여야 합니다.")
    normalized_portions = tuple(value / portion_sum for value in time_block_portions)

    # 1. 원본 ID로 시간 블록 분할
    original_id_blocks = split_by_portions(implicit_df, list(normalized_portions))

    # 2. 시간순으로 ID를 동적으로 리매핑하여 데이터 누수 방지
    user_mapping: Dict[int, int] = {}
    item_mapping: Dict[int, int] = {}
    time_blocks: List[pd.DataFrame] = []

    for block in original_id_blocks:
        remapped_block = block.copy()
        
        current_users = pd.unique(remapped_block["user_id"])
        current_items = pd.unique(remapped_block["item_id"])

        # 이 블록에서 처음 발견된 user/item을 mapping에 추가
        new_users = [u for u in current_users if u not in user_mapping]
        new_items = [i for i in current_items if i not in item_mapping]
        
        for user in new_users:
            user_mapping[user] = len(user_mapping)
        for item in new_items:
            item_mapping[item] = len(item_mapping)

        # 현재까지 누적된 mapping을 사용하여 ID 변환
        remapped_block["user_id"] = remapped_block["user_id"].map(user_mapping)
        remapped_block["item_id"] = remapped_block["item_id"].map(item_mapping)
        
        # NaN 값이 발생하면 안됨 (모든 ID가 mapping에 있어야 함)
        if remapped_block.isnull().values.any():
            raise ValueError("ID 리매핑 후 NaN 값이 발생했습니다. 로직을 확인하세요.")
        
        # 정수형으로 변환
        remapped_block = remapped_block.astype({"user_id": int, "item_id": int})
        
        time_blocks.append(remapped_block)

    num_train_tasks = len(time_blocks) - 1
    if num_train_tasks <= 0:
        raise ValueError("마지막 평가 블록을 제외하고 학습할 블록이 없습니다.")

    train_blocks: List[pd.DataFrame] = []
    eval_splits: List[InteractionSplits] = []
    history_blocks: List[pd.DataFrame] = []

    initial_split = split_block_by_ratios(time_blocks[0], initial_block_split)
    train_blocks.append(initial_split.train)
    eval_splits.append(initial_split)
    history_blocks.append(time_blocks[0])

    future_eval_ratios = _normalize_ratios(future_eval_split)
    for task_idx in range(1, num_train_tasks):
        train_block = time_blocks[task_idx].reset_index(drop=True)
        train_blocks.append(train_block)
        history_blocks.append(time_blocks[task_idx])

        eval_block = time_blocks[task_idx + 1]
        eval_splits.append(split_block_by_ratios(eval_block, future_eval_ratios))

    return ContinualDataset(
        time_blocks=time_blocks,
        train_blocks=train_blocks,
        eval_splits=eval_splits,
        history_blocks=history_blocks,
        user_mapping=user_mapping,
        item_mapping=item_mapping,
    )

def print_task_statistics(dataset: ContinualDataset) -> None:
    """각 태스크의 데이터 분포를 출력한다."""

    print("\n" + "=" * 60)
    print("Task Statistics")
    print("=" * 60)

    print("\n[Time Blocks]")
    for block_idx, block_df in enumerate(dataset.time_blocks, start=1):
        print(f"  Block {block_idx}: total={len(block_df)}, users={block_df['user_id'].nunique()}, items={block_df['item_id'].nunique()}")
        ts_min = block_df['timestamp'].min()
        ts_max = block_df['timestamp'].max()
        print(f"    Timestamp range: {ts_min} ~ {ts_max}")

    print("\n[Training Tasks]")
    for task_idx, (train_block, eval_split) in enumerate(
        zip(dataset.train_blocks, dataset.eval_splits), start=1
    ):
        print(f"  Task {task_idx}:")
        print(
            "    Train={train} | Val={val} | Test={test}".format(
                train=len(train_block),
                val=len(eval_split.val),
                test=len(eval_split.test),
            )
        )
        user_counts = train_block.groupby("user_id").size()
        avg_per_user = user_counts.mean() if not user_counts.empty else 0.0
        print(f"    Train unique users={train_block['user_id'].nunique()} (avg interactions {avg_per_user:.2f})")


def validate_continual_dataset(dataset: ContinualDataset) -> None:
    """누적 leave-last split의 건전성을 검증한다."""

    print("\n" + "=" * 80)
    print("VALIDATION: Cumulative Split Integrity")
    print("=" * 80)

    for idx in range(len(dataset.time_blocks) - 1):
        prev_block = dataset.time_blocks[idx]
        next_block = dataset.time_blocks[idx + 1]
        prev_max = prev_block["timestamp"].max()
        next_min = next_block["timestamp"].min()
        status = "✓" if prev_max <= next_min else "⚠️"
        comparator = "≤" if prev_max <= next_min else ">"
        print(f"Block {idx + 1} → {idx + 2}: {status} {prev_max} {comparator} {next_min}")

    cumulative_train: Optional[pd.DataFrame] = None
    for task_idx, (train_block, eval_split) in enumerate(zip(dataset.train_blocks, dataset.eval_splits), start=1):
        print(f"\n[Task {task_idx}] Train={len(train_block)} | Val={len(eval_split.val)} | Test={len(eval_split.test)}")

        if cumulative_train is None:
            cumulative_train = train_block.copy()
        else:
            cumulative_train = pd.concat([cumulative_train, train_block], ignore_index=True)
        print(f"  Cumulative train interactions: {len(cumulative_train)}")

        if eval_split.val.empty:
            print("  ⚠️ Val split is EMPTY")
        if eval_split.test.empty:
            print("  ⚠️ Test split is EMPTY")

        if len(train_block) == 0:
            print("  ⚠️ Train block is EMPTY")


def validate_timestamp_continuity(dataset: ContinualDataset) -> None:
    """연속 태스크 사이의 timestamp 경계를 검증한다."""

    blocks = dataset.time_blocks
    for task_idx in range(len(blocks) - 1):
        prev_max = blocks[task_idx]["timestamp"].max()
        curr_min = blocks[task_idx + 1]["timestamp"].min()

        if prev_max > curr_min:
            raise ValueError(
                f"Task {task_idx + 1} → {task_idx + 2}: Timestamp overlap detected ({prev_max} > {curr_min})"
            )
        elif prev_max == curr_min:
            print(f"✓ Task {task_idx + 1} → {task_idx + 2}: Boundary equal ({prev_max})")
        else:
            print(f"✓ Task {task_idx + 1} → {task_idx + 2}: Separated ({prev_max} < {curr_min})")
