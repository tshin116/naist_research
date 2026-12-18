#!/usr/bin/env python3
"""Optuna tuning for online gamma-only memory replay adaptation.

The DynaMixBN statistic parameters are fixed to the preceding Optuna result.
Only replay/update hyperparameters are tuned on explicit development subjects.
"""

import argparse
import os
from datetime import datetime
from types import SimpleNamespace

import numpy as np
import optuna
import yaml

from compare_source_tent_oftta import evaluate_method
from config import load_yaml
from metrics import make_criterion, move_criterion_to_device
from utils import get_device, get_target_dataset, set_seed


def parse_args():
    parser = argparse.ArgumentParser(description="Tune gamma-only replay updates without final-test leakage.")
    parser.add_argument("--default_cfg", default="./cfg/default.yaml")
    parser.add_argument("--dataset_cfg", default="./cfg/dataset/wesad_3class.yaml")
    parser.add_argument("--bn_cfg", default="./cfg/algorithm/dynamix_high_trust_bn_optuna_dev5.yaml")
    parser.add_argument("--resume", default="./ckpt_3class")
    parser.add_argument("--validation_subjects", nargs="+", required=True)
    parser.add_argument("--n_trials", type=int, default=25)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default=None)
    parser.add_argument("--study_name", default="DynaMixMemoryGamma")
    parser.add_argument("--output_dir", default=None)
    parser.add_argument("--std_penalty", type=float, default=0.0)
    return parser.parse_args()


def base_config(cli):
    cfg = {}
    cfg.update(load_yaml(cli.default_cfg))
    cfg.update(load_yaml(cli.dataset_cfg))
    cfg.update(load_yaml(cli.bn_cfg))
    cfg.update(
        {
            "resume": cli.resume,
            "seed": cli.seed,
            "memory_enabled": True,
            "memory_size_per_class": 64,
            "memory_balanced": True,
            "memory_sample_mode": "low_entropy",
            "memory_queue_mode": "hard",
            "memory_min_samples": 8,
            "affine_update_mode": "gamma_only",
            "online_update_mode": "predict_then_adapt",
            "coverage_aware_update": False,
            "use_entropy_loss": True,
            "entropy_weight": 1.0,
            "use_memory_diversity_loss": True,
            "use_topology_loss": False,
            "topology_weight": 0.0,
            "use_affine_reg": False,
            "affine_reg_weight": 0.0,
        }
    )
    if cli.device is not None:
        cfg["device"] = cli.device
    return cfg


def sampled_config(trial, base):
    cfg = dict(base)
    samples_per_class = trial.suggest_categorical("memory_samples_per_class", [4, 8, 12, 16, 21])
    cfg.update(
        {
            "memory_tent_lr": trial.suggest_float("memory_tent_lr", 1e-4, 5e-3, log=True),
            "memory_adapt_steps": trial.suggest_int("memory_adapt_steps", 1, 10),
            "diversity_weight": trial.suggest_float("diversity_weight", 0.0, 0.3),
            "confidence_threshold": trial.suggest_float("confidence_threshold", 0.0, 0.8),
            "memory_samples_per_class": samples_per_class,
            "memory_batch_size": samples_per_class * int(base["num_classes"]),
        }
    )
    return cfg


def final_algorithm_config(base, best):
    cfg = dict(base)
    samples_per_class = int(best["memory_samples_per_class"])
    cfg.update(
        {
            "memory_tent_lr": float(best["memory_tent_lr"]),
            "memory_adapt_steps": int(best["memory_adapt_steps"]),
            "diversity_weight": float(best["diversity_weight"]),
            "confidence_threshold": float(best["confidence_threshold"]),
            "memory_samples_per_class": samples_per_class,
            "memory_batch_size": samples_per_class * int(base["num_classes"]),
        }
    )
    dataset_only = {
        "dataset", "dataset_dir", "processed_dir", "use_processed", "subjects",
        "window_seconds", "sampling_rate", "window_size", "num_channels", "num_classes",
        "label_mode", "calibration_windows", "batch_size", "num_workers", "target_shuffle",
        "resume", "model", "target_domain", "out_path", "seed", "device",
    }
    return {key: value for key, value in cfg.items() if key not in dataset_only}


def main():
    cli = parse_args()
    if cli.std_penalty < 0.0:
        raise ValueError("std_penalty must be non-negative")
    if len(set(cli.validation_subjects)) != len(cli.validation_subjects):
        raise ValueError("validation_subjects contains duplicates")

    output_dir = cli.output_dir or os.path.join(
        "./logs/wesad/optuna_memory_gamma",
        f"{datetime.now().strftime('%y%m%d_%H%M%S')}_{cli.study_name}",
    )
    output_dir = os.path.abspath(output_dir)
    os.makedirs(output_dir, exist_ok=True)
    storage = f"sqlite:///{os.path.join(output_dir, 'study.db')}"

    base = base_config(cli)
    device = get_device(base.get("device", "auto"))
    criterion = move_criterion_to_device(make_criterion(SimpleNamespace(**base)), device)
    loaders = {}
    for subject in cli.validation_subjects:
        loaders[subject] = get_target_dataset(SimpleNamespace(**dict(base, target_domain=subject)))

    def objective(trial):
        cfg = sampled_config(trial, base)
        scores = []
        for index, subject in enumerate(cli.validation_subjects):
            set_seed(cli.seed)
            args = SimpleNamespace(**dict(cfg, target_domain=subject))
            metrics = evaluate_method(args, loaders[subject], device, criterion)
            scores.append(metrics["mean_f1"])
            running_objective = float(np.mean(scores) - cli.std_penalty * np.std(scores))
            trial.report(running_objective, step=index)
            if trial.should_prune():
                raise optuna.TrialPruned()
        mean_score = float(np.mean(scores))
        std_score = float(np.std(scores))
        trial.set_user_attr("mean_macro_f1", mean_score)
        trial.set_user_attr("std_macro_f1", std_score)
        trial.set_user_attr("subject_scores", dict(zip(cli.validation_subjects, scores)))
        return mean_score - cli.std_penalty * std_score

    study = optuna.create_study(
        study_name=cli.study_name,
        storage=storage,
        direction="maximize",
        sampler=optuna.samplers.TPESampler(seed=cli.seed),
        pruner=optuna.pruners.MedianPruner(n_startup_trials=5, n_warmup_steps=2),
        load_if_exists=True,
    )
    study.optimize(objective, n_trials=cli.n_trials)
    study.trials_dataframe().to_csv(os.path.join(output_dir, "trials.csv"), index=False)

    best_cfg = final_algorithm_config(base, study.best_params)
    best_cfg_path = os.path.join(output_dir, "dynamix_memory_gamma_optuna_best.yaml")
    with open(best_cfg_path, "w", encoding="utf-8") as handle:
        yaml.safe_dump(best_cfg, handle, sort_keys=False)

    summary = [
        "# Optuna Gamma Replay Tuning",
        "",
        f"- Validation subjects: `{', '.join(cli.validation_subjects)}`",
        f"- Trials requested: `{cli.n_trials}`",
        f"- Objective standard-deviation penalty: `{cli.std_penalty}`",
        f"- Best objective: `{study.best_value:.6f}`",
        f"- Best mean Macro-F1: `{study.best_trial.user_attrs.get('mean_macro_f1', float('nan')):.6f}`",
        f"- Best subject standard deviation: `{study.best_trial.user_attrs.get('std_macro_f1', float('nan')):.6f}`",
        "- Memory is online and predict-then-adapt; final-test subjects must be disjoint.",
        "",
        "## Best Parameters",
        "",
        "```yaml",
        yaml.safe_dump(study.best_params, sort_keys=False).strip(),
        "```",
        "",
        f"Best config: `{best_cfg_path}`",
    ]
    with open(os.path.join(output_dir, "summary.md"), "w", encoding="utf-8") as handle:
        handle.write("\n".join(summary) + "\n")

    print(f"Best objective: {study.best_value:.6f}")
    print(f"Best parameters: {study.best_params}")
    print(f"Output directory: {output_dir}")
    print(f"Best algorithm config: {best_cfg_path}")


if __name__ == "__main__":
    main()
