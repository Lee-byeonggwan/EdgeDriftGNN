"""Optuna 기반 drift-aware LightGCN 하이퍼파라미터 튜닝 스크립트."""

from __future__ import annotations

import argparse
import gc
from pathlib import Path
from typing import List, Dict, Any

import optuna
import torch

import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.train_driftaware import DriftAwareTrainingConfig, run_drift_aware_training, set_random_seed, metrics_to_string


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Optuna로 drift-aware LightGCN 하이퍼파라미터 튜닝")
    parser.add_argument("--dataset", default="100k", choices=["100k", "1m", "10m"], help="MovieLens 데이터셋 선택")
    parser.add_argument("--num-tasks", type=int, default=5, help="지속학습 태스크 개수")
    parser.add_argument("--epochs", type=int, default=300, help="trial당 최대 학습 epoch")
    parser.add_argument("--early-stopping", type=int, default=30, help="early stopping patience")
    parser.add_argument("--seed", type=int, default=2025, help="기본 시드")
    parser.add_argument("--n-trials", type=int, default=20, help="Optuna trial 수")
    parser.add_argument("--study-name", default="driftaware_tuning", help="Optuna study 이름")
    parser.add_argument("--storage", default=None, help="Optuna storage URI (예: sqlite:///optuna.db)")
    parser.add_argument("--log-dir", default="runs/optuna_drift", help="trial 로그 저장 경로")
    return parser


def evaluate_trial_results(results: Dict[str, Any]) -> float:
    """각 태스크의 future-validation Recall@20 평균을 목적 함수로 사용한다."""

    recall_scores = []
    for task in results.get("tasks", []):
        val_metrics = task.get("val") or {}
        recall_dict = val_metrics.get("recall") or {}
        recall_20 = recall_dict.get(20)
        if recall_20 is not None:
            recall_scores.append(float(recall_20))

    if not recall_scores:
        raise optuna.exceptions.TrialPruned("유효한 Recall@20 검증 점수가 없습니다.")

    return sum(recall_scores) / len(recall_scores)


def create_objective(args: argparse.Namespace):
    log_root = Path(args.log_dir)
    log_root.mkdir(parents=True, exist_ok=True)

    def objective(trial: optuna.Trial) -> float:
        lambda_drift = trial.suggest_float("lambda_drift", 0.05, 1.5)
        beta_ema = trial.suggest_float("beta_ema", 0.0, 1.0)
        min_weight = trial.suggest_float("min_weight", 0.1, 0.9)
        norm_threshold = trial.suggest_float("norm_threshold", 1e-5, 5e-2, log=True)
        warmup_epochs = trial.suggest_int("warmup_epochs", 0, 6)

        trial_seed = args.seed 
        set_random_seed(trial_seed)

        config = DriftAwareTrainingConfig(
            dataset=args.dataset,
            num_tasks=args.num_tasks,
            epochs=args.epochs,
            early_stopping_patience=args.early_stopping,
            seed=trial_seed,
            log_dir=log_root / f"trial_{trial.number}",
            lambda_drift=lambda_drift,
            beta_ema=beta_ema,
            min_weight=min_weight,
            norm_threshold=norm_threshold,
            warmup_epochs=warmup_epochs,
            enable_drift=True,
        )

        results = run_drift_aware_training(config)
        score = evaluate_trial_results(results)

        trial.set_user_attr("task_results", results["tasks"])

        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        gc.collect()

        return score

    return objective


def main() -> None:
    parser = build_arg_parser()
    args = parser.parse_args()

    study_kwargs = {
        "direction": "maximize",
        "study_name": args.study_name,
    }
    if args.storage:
        study_kwargs["storage"] = args.storage
        study_kwargs["load_if_exists"] = True

    study = optuna.create_study(**study_kwargs)
    objective = create_objective(args)

    study.optimize(objective, n_trials=args.n_trials, gc_after_trial=True)

    best = study.best_trial
    print("\n=== Optuna Results ===")
    print(f"Best trial #{best.number}: score={best.value:.5f}")
    print("  Best params:")
    for key, val in best.params.items():
        print(f"    {key}: {val}")

    if "task_results" in best.user_attrs:
        print("\n  Best trial's test metrics:")
        task_results = best.user_attrs["task_results"]
        for result in task_results:
            test_metrics = result.get("test") or {}
            test_str = metrics_to_string(test_metrics) if test_metrics else ""
            print(f"    Task {result['task']}: test={test_str}")


if __name__ == "__main__":
    main()